// Browser check of the dashboard (ADR-0003 #29): every page loads without a Streamlit error, gets a screenshot (an artifact
// for a person to look at; no pixel baselines), and an axe accessibility scan. The job fails on any "critical" axe finding
// or a page that shows an exception; "serious" and lower findings are listed in ui-report/axe.json for review.
import { chromium } from "playwright";
import AxeBuilder from "@axe-core/playwright";
import fs from "node:fs";

const BASE = process.env.UI_BASE || "http://localhost:8501";
const PAGES = ["", "overview", "brief", "price-drivers", "cross-border", "grid", "forecast", "weather", "model-lab",
               "battery", "play", "about", "guide"];
fs.mkdirSync("ui-report", { recursive: true });
const browser = await chromium.launch();
const context = await browser.newContext({ viewport: { width: 1366, height: 900 } });   // axe needs a page from a context
const page = await context.newPage();
const report = [];
let failed = 0;
for (const path of PAGES) {
  const name = path || "home";
  await page.goto(`${BASE}/${path}`, { waitUntil: "networkidle", timeout: 120000 });
  await page.waitForSelector("[data-testid='stMain']", { timeout: 120000 });
  await page.waitForFunction(() => !document.querySelector("[data-testid='stStatusWidget']"), null, { timeout: 120000 }).catch(() => {});
  const exceptions = await page.locator("[data-testid='stException']").count();
  await page.screenshot({ path: `ui-report/${name}.png`, fullPage: true });
  const axe = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa"]).analyze();
  const critical = axe.violations.filter((v) => v.impact === "critical");
  report.push({ page: name, exceptions, violations: axe.violations.map((v) => ({ id: v.id, impact: v.impact, nodes: v.nodes.length, help: v.help })) });
  console.log(`${name}: ${exceptions} exceptions, ${axe.violations.length} axe findings (${critical.length} critical)`);
  if (exceptions || critical.length) failed++;
}
fs.writeFileSync("ui-report/axe.json", JSON.stringify(report, null, 2));
await browser.close();
if (failed) { console.error(`${failed} pages failed`); process.exit(1); }
