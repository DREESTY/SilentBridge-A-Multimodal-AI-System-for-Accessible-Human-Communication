import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import { CameraStage } from "@/components/camera-stage";
import { useCamera } from "@/hooks/use-camera";

const stream = () => {
  const track = { stop: vi.fn(), addEventListener: vi.fn() };
  return { track, stream: { getTracks: () => [track], getVideoTracks: () => [track] } as unknown as MediaStream };
};
const setCamera = (getUserMedia?: unknown) =>
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: getUserMedia && { getUserMedia } });

afterEach(() => setCamera());

describe("camera", () => {
  it.each([
    ["NotAllowedError", "Camera access is blocked"],
    ["NotFoundError", "No camera found"],
    ["NotReadableError", "The camera is busy"],
  ])("explains %s", async (name, title) => {
    setCamera(vi.fn().mockRejectedValue(new DOMException("", name)));
    const { result } = renderHook(useCamera);
    await act(() => result.current.start());
    expect(result.current.state).toBe("error");
    expect(result.current.problem?.title).toBe(title);
  });

  it("explains an insecure page", async () => {
    const { result } = renderHook(useCamera);
    await act(() => result.current.start());
    expect(result.current.problem?.title).toBe("The camera needs a secure page");
  });

  it("never asks for the microphone, and releases the camera on stop", async () => {
    const fake = stream();
    const getUserMedia = vi.fn().mockResolvedValue(fake.stream);
    setCamera(getUserMedia);
    const { result } = renderHook(useCamera);
    await act(() => result.current.start());
    expect(getUserMedia.mock.calls[0]![0]).toMatchObject({ audio: false });
    expect(result.current.state).toBe("on");
    act(() => result.current.stop());
    expect(fake.track.stop).toHaveBeenCalled();
    expect(result.current.state).toBe("idle");
  });

  it("releases the camera if permission arrives after leaving the page", async () => {
    const fake = stream();
    let allow!: (s: MediaStream) => void;
    setCamera(() => new Promise<MediaStream>((resolve) => (allow = resolve)));
    const { result, unmount } = renderHook(useCamera);
    act(() => void result.current.start());
    unmount();
    allow(fake.stream);
    await waitFor(() => expect(fake.track.stop).toHaveBeenCalled());
  });

  it("offers a retry with the reason on screen", () => {
    render(
      <CameraStage videoRef={{ current: null }} state="error" problem={{ title: "Blocked", help: "Allow it." }} onStart={vi.fn()} prompt="" />,
    );
    expect(screen.getByRole("alert")).toHaveTextContent("Allow it.");
    expect(screen.getByRole("button", { name: "Try again" })).toBeEnabled();
  });
});
