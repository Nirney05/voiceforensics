import "./globals.css";
import Link from "next/link";
import type { Metadata } from "next";
import type { ReactNode } from "react";
import { AudioStoreProvider } from "@/components/AudioStore";
import { ThemeToggle } from "@/components/ThemeToggle";

export const metadata: Metadata = {
  title: { default: "VoiceForensics — Audio Research Workstation", template: "%s · VoiceForensics" },
  description: "An audio research workstation for comparing acoustic signals associated with synthetic speech.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body className="flex min-h-screen flex-col">
        <a className="skip-link" href="#main">Skip to content</a>
        <header className="site-header">
          <nav aria-label="Main" className="site-shell nav-inner">
            <Link href="/" className="wordmark">
              <span className="signal-mark" aria-hidden="true"><i /><i /><i /><i /><i /></span>
              VoiceForensics
            </Link>
            <div className="nav-links">
              <Link href="/workspace">Workspace</Link>
              <Link href="/models">Models</Link>
              <Link href="/research">Research</Link>
            </div>
            <div className="nav-actions">
              <ThemeToggle />
              <Link href="/upload" className="primary-action nav-upload">New analysis <span aria-hidden="true">↗</span></Link>
            </div>
          </nav>
        </header>
        <AudioStoreProvider>
          <main id="main" className="site-shell main-shell">{children}</main>
        </AudioStoreProvider>
        <footer className="site-footer">
          <div className="site-shell flex flex-wrap items-center justify-between gap-3 py-5">
            <p>Research estimates only. Independent evidence is required for authenticity or legal conclusions.</p>
            <Link href="/settings/privacy">Privacy settings</Link>
          </div>
        </footer>
      </body>
    </html>
  );
}
