import Link from "next/link";
import sample from "@/data/procedural-sample.json";

export default function Landing() {
  return (
    <div className="landing">
      <section className="hero" aria-labelledby="intro">
        <div>
          <p className="scope-label"><span /> Procedural audio demo</p>
          <h1 id="intro">Analyze acoustic signals associated with synthetic speech.</h1>
          <p className="hero-description">
            Compare model estimates, inspect the audio timeline, and see where the evidence is inconclusive.
            The bundled models have been evaluated on generated signals only.
          </p>
          <div className="flex flex-wrap items-center gap-3">
            <Link href="/upload" className="primary-action">Analyze a recording <span aria-hidden="true">↗</span></Link>
            <Link href="/research" className="secondary-action">View research</Link>
          </div>
          <p className="mt-5 text-sm text-slate-500">WAV, MP3 and FLAC accepted</p>
        </div>
        <figure className="sample-panel">
          <div className="sample-heading">
            <div><p className="eyebrow">Procedural sample</p><figcaption>Example audio signal</figcaption></div>
            <span className="sample-format">WAV</span>
          </div>
          <div className="sample-trace" aria-hidden="true">
            <div className="sample-bars">
              {sample.peak.map((peak, index) => <i key={index} style={{ height: `${peak}%` }} />)}
            </div>
          </div>
          <div className="sample-scale" aria-hidden="true"><span>0.00 s</span><span>{(sample.seconds / 2).toFixed(2)} s</span><span>{sample.seconds.toFixed(2)} s</span></div>
          <audio controls preload="none" src="/procedural-sample.wav" aria-label="Play procedural audio sample" className="sample-audio" />
          <div className="sample-footer">
            <span>Generated signal · {sample.seconds.toFixed(2)} s</span>
            <Link href="/upload?sample=procedural">Analyze sample <span aria-hidden="true">↗</span></Link>
          </div>
        </figure>
      </section>
      <section className="outcome-section" aria-labelledby="outcomes">
        <div className="section-heading">
          <h2 id="outcomes">How to read a result</h2>
          <Link href="/models">Inspect model cards <span aria-hidden="true">↗</span></Link>
        </div>
        <div className="outcome-grid">
          <article><span className="outcome-dot bg-genuine" /><h3>Likely genuine</h3><p>The primary score is on the genuine-like side of its calibrated band.</p></article>
          <article><span className="outcome-dot bg-synthetic" /><h3>Likely synthetic</h3><p>The primary score is on the synthetic-like side of its calibrated band.</p></article>
          <article><span className="outcome-dot bg-unsure" /><h3>Inconclusive</h3><p>Weak, conflicting, or out-of-domain evidence can keep the system from issuing an estimate.</p></article>
        </div>
      </section>
      <section className="landing-privacy">
        <div><h2>Control how long recordings are kept</h2><p>Audio is encrypted at rest. The default removes the server copy after processing.</p></div>
        <Link href="/settings/privacy" className="secondary-action">Manage privacy</Link>
      </section>
    </div>
  );
}
