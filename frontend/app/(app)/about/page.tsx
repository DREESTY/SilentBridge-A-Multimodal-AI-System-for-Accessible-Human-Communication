import type { Metadata } from "next";
import { PageHeader } from "@/components/app-shell";
import { REPOSITORY } from "@/lib/site";

export const metadata: Metadata = { title: "How it works" };

const SECTIONS = [
  ["architecture", "Architecture"],
  ["methods", "Methods"],
  ["limits", "Limits"],
  ["privacy", "Privacy"],
  ["data", "Data and credits"],
] as const;

const PATHS = [
  { name: "Signing", color: "var(--sign)", steps: ["Camera", "75 landmarks per frame, found in your browser", "Sliding window and smoothing", "BiLSTM or Transformer", "Word, or “not sure”"] },
  { name: "Lip reading", color: "var(--lip)", steps: ["Silent video", "Mouth cropped in each frame", "CNN and temporal encoder", "CTC decoding", "Text with a confidence"] },
  { name: "Speech", color: "var(--speech)", steps: ["Microphone", "Five-second recordings", "Whisper", "Text"] },
];

const h2 = "text-3xl font-bold";
const prose = "mt-4 max-w-3xl space-y-4 text-lg text-muted [&_strong]:text-ink";

export default function Page() {
  return (
    <>
      <PageHeader title="How SilentBridge works">
        What happens between a movement and a word, what it can&apos;t do, and what happens to your data.
      </PageHeader>
      <nav aria-label="On this page" className="mb-10 flex gap-2 overflow-x-auto">
        {SECTIONS.map(([id, label]) => (
          <a key={id} href={`#${id}`} className="flex min-h-11 shrink-0 items-center rounded-full bg-panel px-4 font-medium hover:bg-line/60">{label}</a>
        ))}
      </nav>
      <div className="grid gap-14">
        <section id="architecture">
          <h2 className={h2}>Architecture</h2>
          <div className="mt-6 grid gap-6">
            {PATHS.map((path) => (
              <div key={path.name}>
                <h3 className="mb-2 text-xl font-bold">{path.name}</h3>
                <ol className="flex flex-wrap items-center gap-y-2">
                  {path.steps.map((step, i) => (
                    <li key={step} className="flex items-center">
                      {i > 0 && <span aria-hidden className="h-0.5 w-6" style={{ background: path.color }} />}
                      <span className="rounded-xl border-2 px-3.5 py-2 font-medium" style={{ borderColor: path.color }}>{step}</span>
                    </li>
                  ))}
                </ol>
              </div>
            ))}
          </div>
          <div className={prose}>
            <p>
              The three paths meet in a fusion step. It weighs each result by confidence and leaves out anything missing.
              A FastAPI service runs the models, and PostgreSQL keeps recognised text and practice scores.
            </p>
          </div>
        </section>
        <section id="methods">
          <h2 className={h2}>Methods</h2>
          <div className={prose}>
            <p><strong>Signs.</strong> Landmarks are centred on your shoulders and scaled by their width, so distance from the camera matters less. Three models were trained on the same data: a random forest, a BiLSTM and a Transformer. The one with the best validation score is used.</p>
            <p><strong>“Not sure” is a real answer.</strong> Confidence is calibrated on validation recordings, and a threshold is set there. Anything below it is reported as uncertain instead of being turned into a word.</p>
            <p><strong>Lip reading.</strong> The mouth is found, levelled and cropped in every frame. A network trained with CTC spells out characters, and a beam search keeps them to known words. The model has no audio input at all.</p>
            <p><strong>Combining.</strong> Simple pooling of the separate results is compared with two learned fusion networks, with clear, degraded, missing and contradictory inputs.</p>
            <p><strong>Practice scores.</strong> Your movement is time-aligned with a real recording. Position, handshape, orientation and movement are then compared against the natural variation between signers.</p>
          </div>
        </section>
        <section id="limits">
          <h2 className={h2}>Limits</h2>
          <ul className="mt-4 grid max-w-3xl list-disc gap-3 pl-6 text-lg text-muted marker:text-accent">
            <li><strong className="text-ink">Single signs only.</strong> ISL has its own grammar, facial expressions and use of space. Recognising words one by one is not translation.</li>
            <li><strong className="text-ink">A small group of signers.</strong> The recordings come from a small group of deaf students at one school for the Deaf in Chennai. Regional variants, ages and signing styles beyond theirs are not represented.</li>
            <li><strong className="text-ink">Studio conditions.</strong> Training clips have steady cameras and good light. Expect more mistakes in dim rooms or at unusual angles.</li>
            <li><strong className="text-ink">Lip reading covers 51 words.</strong> It learned from British English command sentences and can&apos;t read ordinary conversation.</li>
            <li><strong className="text-ink">Not for critical use.</strong> Don&apos;t use it for medical, legal or emergency communication. Ask for a qualified interpreter.</li>
          </ul>
        </section>
        <section id="privacy">
          <h2 className={h2}>Privacy</h2>
          <ul className="mt-4 grid max-w-3xl list-disc gap-3 pl-6 text-lg text-muted marker:text-accent">
            <li>The camera and microphone start only when you press a button, and the page shows when they are on.</li>
            <li>While signing or practising, the picture stays in your browser. Only landmark coordinates are sent.</li>
            <li>Lip-reading video and voice recordings are sent to the server, processed in a temporary folder, and deleted straight away.</li>
            <li>Recognised text and practice scores are saved under a random ID kept in this browser. You can turn saving off, or delete everything, from the dashboard.</li>
          </ul>
        </section>
        <section id="data">
          <h2 className={h2}>Data and credits</h2>
          <div className={prose}>
            <p><strong>INCLUDE</strong> by Sridhar, Ganesan, Kumar and Khapra (2020), with landmarks from the OpenHands release by AI4Bharat. CC BY 4.0. The practice figures are derived from these recordings.</p>
            <p><strong>GRID</strong> by Cooke, Barker, Cunningham and Shao (2006). CC BY 4.0.</p>
            <p><strong>MediaPipe</strong> by Google and <strong>Whisper</strong> by OpenAI provide landmark tracking and speech recognition.</p>
            <p>Model cards, dataset notes and training commands are in the <a className="font-semibold text-brand underline" href={REPOSITORY}>source repository</a>.</p>
          </div>
        </section>
      </div>
    </>
  );
}
