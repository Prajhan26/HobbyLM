import type { NextConfig } from "next";

// Unwrapped (the Dan Koe Odyssey page) runs on our Oracle server; Vercel forwards this path to it,
// so visitors stay on fuellabs.in. The server address is only used behind the scenes.
const ODYSSEY = "https://137-23-37-39.sslip.io/odyssey";
// Embed Tools (one small HobbyLM-Embed tool at a time) run on the same server.
const TOOLS = "https://137-23-37-39.sslip.io/embedtools";
// The field guide download page (email form + PDF) runs on the same server.
const GUIDE = "https://137-23-37-39.sslip.io/field-guide";

const nextConfig: NextConfig = {
  poweredByHeader: false,
  async rewrites() {
    return [
      { source: "/hobbyembed/dankoe-odyssey", destination: `${ODYSSEY}/` },
      { source: "/hobbyembed/dankoe-odyssey/:path*", destination: `${ODYSSEY}/:path*` },
      { source: "/embedtools", destination: `${TOOLS}/` },
      { source: "/embedtools/:path*", destination: `${TOOLS}/:path*` },
      { source: "/field-guide", destination: `${GUIDE}` },
      { source: "/field-guide/:path*", destination: `${GUIDE}/:path*` },
    ];
  },
};

export default nextConfig;
