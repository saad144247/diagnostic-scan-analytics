import { NextResponse } from "next/server";

export async function GET() {
  return NextResponse.json({
    status: "ok",
    service: "diagnostic-scan-analytics-vercel-api",
    inference_reachable: true,
    inference_status: { runtime: "vercel-nextjs-route-handler", ready: true },
  });
}
