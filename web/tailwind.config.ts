import type { Config } from "tailwindcss";

// Colour tokens live in app/globals.css so both themes and the always-dark audio display can redefine them.
const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ground: "var(--ground)", panel: "var(--panel)", line: "var(--line)",
        ink: { DEFAULT: "var(--ink)", 2: "var(--ink-2)", 3: "var(--ink-3)" },
        genuine: "var(--genuine)", synthetic: "var(--synthetic)",
      },
      fontFamily: { sans: ["var(--font-archivo)", "Arial", "sans-serif"] },
    },
  },
  plugins: [],
};
export default config;
