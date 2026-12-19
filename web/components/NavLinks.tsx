"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [["/workspace", "My analyses"], ["/models", "Models"], ["/research", "Research"]] as const;

export function NavLinks() {
  const path = usePathname();
  return (
    <div className="nav-links">
      {LINKS.map(([href, label]) => <Link key={href} href={href} aria-current={path === href ? "page" : undefined}>{label}</Link>)}
    </div>
  );
}
