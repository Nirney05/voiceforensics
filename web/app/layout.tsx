import "./globals.css";
import localFont from "next/font/local";
import Link from "next/link";
import type { Metadata } from "next";
import type { ReactNode } from "react";
import { AudioStoreProvider } from "@/components/AudioStore";
import { Logo } from "@/components/icons";
import { NavLinks } from "@/components/NavLinks";
import { ThemeToggle } from "@/components/ThemeToggle";

const archivo = localFont({
  src: "./fonts/archivo-latin.woff2", variable: "--font-archivo", weight: "100 900",
  declarations: [{ prop: "font-stretch", value: "62% 125%" }],
});

export const metadata: Metadata = {
  title: { default: "VoiceForensics: is that voice real?", template: "%s · VoiceForensics" },
  description: "Check a recording for signs of synthetic speech, and see what each detection model found.",
};

// Runs before first paint so a saved light theme never flashes dark.
const applyTheme = `try{document.documentElement.dataset.theme=localStorage.getItem("vf-theme")||"dark"}catch{}`;

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={archivo.variable} suppressHydrationWarning>
      <head><script dangerouslySetInnerHTML={{ __html: applyTheme }} /></head>
      <body>
        <a className="skip-link" href="#main">Skip to content</a>
        <header className="topbar">
          <nav aria-label="Main" className="shell">
            <Link href="/" className="wordmark"><Logo />VoiceForensics</Link>
            <NavLinks />
            <div className="nav-end">
              <ThemeToggle />
              <Link href="/upload" className="btn btn-quiet">New analysis</Link>
            </div>
          </nav>
        </header>
        <AudioStoreProvider>
          <main id="main" className="shell main">{children}</main>
        </AudioStoreProvider>
        <footer className="footer">
          <div className="shell">
            <p>A research tool. Its estimates are not proof, and must not be used as legal evidence on their own.</p>
            <Link href="/settings/privacy" className="link">Privacy settings</Link>
          </div>
        </footer>
      </body>
    </html>
  );
}
