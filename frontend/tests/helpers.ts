import { vi } from "vitest";

export const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

/** Answer API paths from a table. An unlisted path fails the test loudly. */
export function mockApi(routes: Record<string, () => Response | Promise<Response>>) {
  const calls: { path: string; init: RequestInit }[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init: RequestInit = {}) => {
      const path = new URL(url).pathname.replace(/^\/api/, "");
      calls.push({ path, init });
      const route = routes[`${init.method ?? "GET"} ${path}`];
      if (!route) throw new Error(`Unexpected request: ${init.method ?? "GET"} ${path}`);
      return route();
    }),
  );
  return calls;
}
