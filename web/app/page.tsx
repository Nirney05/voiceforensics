import Link from "next/link";
import { Icon } from "@/components/icons";
import { SampleTape } from "@/components/SampleTape";
import { DemoNote, Section } from "@/components/ui";
import { HOSTED } from "@/lib/api";

export default function Landing() {
  return (
    <>
      <section className="home-top" aria-labelledby="intro">
        <h1 id="intro">Is that voice real?</h1>
        <div className="space-y-5">
          <p>Upload a recording. Several detection models score it for signs of synthetic speech, and you see where they agree,
            where they don’t, and when there isn’t enough to go on.</p>
          <Link href="/upload" className="btn btn-primary">Analyze a recording <Icon name="arrow" /></Link>
        </div>
      </section>
      <SampleTape />
      <div className="mt-8">{HOSTED ? (
        <p className="demo-note">
          <Icon name="info" />
          <span><strong>Research models.</strong> In our test on real-world recordings, the main model had an error rate of about 21%, so
            don’t treat an answer as proof. <Link href="/models" className="link">See the models</Link></span>
        </p>
      ) : <DemoNote><Link href="/research" className="link">See the test results</Link></DemoNote>}</div>

      <Section title="Three possible answers">
        <div className="scale scale-lg" style={{ paddingTop: 0 }} aria-hidden="true">
          <div className="scale-track">
            <i className="zone-genuine" style={{ width: "33.33%" }} /><i className="zone-unsure" style={{ width: "33.33%" }} /><i className="zone-synthetic" />
          </div>
        </div>
        <div className="explain">
          <div><h3>Likely genuine</h3><p>The score is low. The recording looks more like the genuine audio the models learned from.</p></div>
          <div><h3>Inconclusive</h3><p>The score is in between, the models contradict each other, or the recording is unusable. You get no guess.</p></div>
          <div><h3>Likely synthetic</h3><p>The score is high. The recording looks more like the synthetic audio the models learned from.</p></div>
        </div>
      </Section>

      <Section title="What happens to your recording">
        <p className="text-ink-2" style={{ maxWidth: "68ch" }}>It’s encrypted while it’s stored, and deleted as soon as the analysis finishes unless
          you choose to keep it longer. Playback uses the copy in your browser, so the server never sends your audio back.{" "}
          <Link href="/settings/privacy" className="link">More about privacy</Link></p>
      </Section>
    </>
  );
}
