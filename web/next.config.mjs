/** @type {import('next').NextConfig} */
const nextConfig = {
  output: "standalone",
  reactStrictMode: true,
  // Allow the API's 20 MiB file limit plus multipart form headers.
  experimental: { proxyClientMaxBodySize: 21 * 1024 * 1024 },
  async headers() {
    const development = process.env.NODE_ENV === "development";
    const backend = process.env.NEXT_PUBLIC_API_BASE;
    const connection = backend?.startsWith("http") ? new URL(backend).origin : "";
    const csp = [
      "default-src 'self'", "base-uri 'self'", "object-src 'none'", "frame-ancestors 'none'",
      "form-action 'self'", `script-src 'self' 'unsafe-inline'${development ? " 'unsafe-eval'" : ""}`,
      "style-src 'self' 'unsafe-inline'", "img-src 'self' data:", "media-src 'self' blob:",
      `connect-src 'self' blob:${connection ? ` ${connection}` : ""}`, "worker-src 'self' blob:",
    ].join("; ");
    return [{ source: "/:path*", headers: [
      { key: "Content-Security-Policy", value: csp },
      { key: "Referrer-Policy", value: "no-referrer" },
      { key: "X-Content-Type-Options", value: "nosniff" },
      { key: "Permissions-Policy", value: "microphone=(), camera=(), geolocation=()" },
    ] }];
  },
  async rewrites() {
    const apiBase = (process.env.VF_API_BASE ?? "http://127.0.0.1:8000").replace(/\/+$/, "");
    return [{ source: "/api/:path*", destination: `${apiBase}/:path*` }];
  },
};
export default nextConfig;
