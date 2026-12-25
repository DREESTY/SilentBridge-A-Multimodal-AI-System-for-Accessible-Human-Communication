import { ArrowRight, Camera, Eye, GraduationCap, MessageSquareText, ScanLine, ShieldCheck } from "lucide-react";
import Link from "next/link";
import { Footer } from "@/components/footer";
import { HeroSigner } from "@/components/hero-signer";
import { Logo } from "@/components/logo";
import { ThemeToggle } from "@/components/theme";
import { Button } from "@/components/ui/button";
import { MODALITY } from "@/lib/site";

const CAPABILITIES = [
  {
    href: "/translate",
    modality: MODALITY.sign,
    title: "Sign a word, read it as text",
    text: "Recognises 262 isolated Indian Sign Language signs from your webcam, with a confidence score for each. Edit the text, then have it spoken aloud.",
    action: "Open the translator",
  },
  {
    href: "/lip-reading",
    modality: MODALITY.lip,
    title: "Read lips from silent video",
    text: "Turns lip movement into text without using any audio. It understands a small set of English command sentences, and says so when it is guessing.",
    action: "Try lip reading",
  },
  {
    href: "/multimodal",
    modality: MODALITY.fusion,
    title: "Combine signing, lips and speech",
    text: "Weighs each input by how sure it is. You see what every input read, how much it counted, and when they disagree.",
    action: "Combine inputs",
  },
];

const STEPS = [
  { icon: Camera, title: "Your camera", text: "Starts only when you press start. For signing, the picture never leaves your device." },
  { icon: ScanLine, title: "Landmarks", text: "MediaPipe finds 75 points on your body and hands in every frame." },
  { icon: Eye, title: "Movement over time", text: "A neural network reads how those points move, not a single pose." },
  { icon: MessageSquareText, title: "Words, or an honest “not sure”", text: "Confident signs become text. Anything else is left out, never invented." },
];

const TECHNOLOGY = [
  ["Sign recognition", "PyTorch BiLSTM and Transformer encoders on MediaPipe Holistic landmarks, trained on INCLUDE"],
  ["Lip reading", "CNN–BiLSTM and 3D-CNN–Transformer networks with character CTC, trained on GRID video"],
  ["Fusion", "Confidence-weighted pooling compared with learned feature and attention fusion"],
  ["Speech", "Whisper for speech to text, your browser’s own voices for text to speech"],
  ["Practice", "Dynamic time warping against recordings of real signers"],
  ["Platform", "Next.js, FastAPI and PostgreSQL"],
];

export default function Landing() {
  return (
    <>
      <div className="bg-[linear-gradient(170deg,#0b5563_0%,#062a32_62%)] text-white">
        <header className="mx-auto flex max-w-6xl items-center justify-between px-5 py-4">
          <Logo />
          <nav aria-label="Main" className="flex items-center gap-1">
            <Link href="/learn" className="hidden min-h-11 items-center rounded-xl px-4 hover:bg-white/10 sm:flex">
              Learn ISL
            </Link>
            <Link href="/about" className="hidden min-h-11 items-center rounded-xl px-4 hover:bg-white/10 sm:flex">
              How it works
            </Link>
            <ThemeToggle className="text-white hover:bg-white/10" />
            <Button asChild variant="inverse">
              <Link href="/dashboard">Open app</Link>
            </Button>
          </nav>
        </header>
        <main id="main" className="mx-auto grid max-w-6xl items-center gap-x-8 px-5 pt-8 pb-10 lg:grid-cols-2 lg:pt-4">
          <div>
            <h1 className="text-5xl font-bold sm:text-6xl">Communication Without Barriers.</h1>
            <p className="mt-5 max-w-xl text-xl text-white/85">
              SilentBridge turns Indian Sign Language signs and lip movement into text and speech, so a conversation can
              start before everyone knows the same language.
            </p>
            <div className="mt-8 flex flex-wrap gap-3">
              <Button asChild variant="inverse" size="large">
                <Link href="/translate">
                  Start signing <ArrowRight aria-hidden />
                </Link>
              </Button>
              <Button asChild size="large" className="border border-white/40 bg-transparent text-white hover:bg-white/10">
                <Link href="/learn">Learn a sign</Link>
              </Button>
            </div>
          </div>
          <figure>
            <HeroSigner />
            <figcaption className="mt-2 text-center text-sm text-white/75">
              Real recorded signs, seen the way the recogniser sees them.
            </figcaption>
          </figure>
        </main>
      </div>

      <section aria-labelledby="capabilities" className="mx-auto max-w-6xl px-5 py-16 sm:py-20">
        <h2 id="capabilities" className="max-w-2xl text-4xl font-bold">Three ways to be understood</h2>
        <div className="mt-9 divide-y border-y">
          {CAPABILITIES.map(({ href, modality, title, text, action }) => (
            <article key={href} className="grid items-center gap-x-8 gap-y-4 py-8 md:grid-cols-[4.5rem_minmax(0,1fr)_auto]">
              <span
                className="grid size-16 place-items-center rounded-2xl text-white"
                style={{ background: modality.color }}
              >
                <modality.icon aria-hidden className="size-8" />
              </span>
              <div>
                <h3 className="text-2xl font-bold">{title}</h3>
                <p className="mt-2 max-w-2xl text-lg text-muted">{text}</p>
              </div>
              <Button asChild variant="outline" className="justify-self-start">
                <Link href={href}>{action}</Link>
              </Button>
            </article>
          ))}
        </div>
      </section>

      <section aria-labelledby="how" className="bg-panel">
        <div className="mx-auto max-w-6xl px-5 py-16 sm:py-20">
          <h2 id="how" className="text-4xl font-bold">From movement to meaning</h2>
          <ol className="mt-9 grid gap-x-8 gap-y-9 sm:grid-cols-2 lg:grid-cols-4">
            {STEPS.map(({ icon: Icon, title, text }) => (
              <li key={title}>
                <Icon aria-hidden className="size-9 text-brand" strokeWidth={1.7} />
                <h3 className="mt-4 text-xl font-bold">{title}</h3>
                <p className="mt-2 text-muted">{text}</p>
              </li>
            ))}
          </ol>
        </div>
      </section>

      <section aria-labelledby="mission" className="mx-auto grid max-w-6xl gap-10 px-5 py-16 sm:py-20 lg:grid-cols-2">
        <div>
          <h2 id="mission" className="text-4xl font-bold">Built to assist, not to replace</h2>
          <p className="mt-5 text-lg text-muted">
            Sign languages are complete languages with their own grammar. SilentBridge recognises single signs. It does
            not translate signed sentences, and it is no substitute for an interpreter or for learning to sign.
          </p>
          <p className="mt-4 text-lg text-muted">
            That is why it shows its confidence, publishes its error rates, and includes a place to learn.
          </p>
          <div className="mt-7 flex flex-wrap gap-3">
            <Button asChild>
              <Link href="/learn">
                <GraduationCap aria-hidden /> Learn ISL signs
              </Link>
            </Button>
            <Button asChild variant="outline">
              <Link href="/about#privacy">
                <ShieldCheck aria-hidden /> How your privacy works
              </Link>
            </Button>
          </div>
        </div>
        <div>
          <h2 className="text-2xl font-bold">What it&apos;s made of</h2>
          <dl className="mt-5 divide-y border-y">
            {TECHNOLOGY.map(([name, text]) => (
              <div key={name} className="grid gap-1 py-3 sm:grid-cols-[9.5rem_minmax(0,1fr)]">
                <dt className="font-semibold">{name}</dt>
                <dd className="text-muted">{text}</dd>
              </div>
            ))}
          </dl>
        </div>
      </section>
      <Footer />
    </>
  );
}
