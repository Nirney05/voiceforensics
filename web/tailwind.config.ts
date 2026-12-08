import type { Config } from "tailwindcss";

const slate = Object.fromEntries([50, 100, 200, 300, 400, 500, 600, 700, 800, 900].map(
  (shade) => [shade, `rgb(var(--slate-${shade}) / <alpha-value>)`],
));

const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        slate,
        genuine: { DEFAULT: "var(--genuine)", soft: "var(--genuine-soft)" },
        synthetic: { DEFAULT: "var(--synthetic)", soft: "var(--synthetic-soft)" },
        unsure: { DEFAULT: "var(--unsure)", soft: "var(--unsure-soft)" },
      },
      fontFamily: { mono: ["ui-monospace", "SFMono-Regular", "Menlo", "monospace"] },
    },
  },
  plugins: [],
};
export default config;
