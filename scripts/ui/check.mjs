// Browser check of the dashboard (ADR-0003 #29): every page loads without a Streamlit error, gets a screenshot (an artifact
// for a person to look at; no pixel baselines), and an axe accessibility scan. The job fails on any "critical" axe finding
// or a page that shows an exception; "serious" and lower findings are listed in ui-report/axe.json for review.
// Speed budget (E2): per page, the time to the first content block (a KPI card, chart or hero) and until Streamlit has
// finished the script. Both go to ui-report/speed.json and the job summary; a page over its budget fails the job.
// The budgets are generous on purpose (a shared CI runner, cold caches): they catch a page that got several times slower.
import { chromium } from "playwright";
import AxeBuilder from "@axe-core/playwright";
import fs from "node:fs";

const BASE = process.env.UI_BASE || "http://localhost:8501";
const FIRST_BUDGET_MS = Number(process.env.UI_FIRST_BUDGET_MS || 20000);
const DONE_BUDGET_MS = Number(process.env.UI_DONE_BUDGET_MS || 45000);
const FIRST = ".kpi, .js-plotly-plot, .hero, .takeaway, .tbl, .flow, [data-testid='stException']";   // a content block, not the title
const PAGES = ["", "overview", "brief", "price-drivers", "cross-border", "grid", "forecast", "weather", "model-lab",
               "battery", "play", "about", "guide"];
fs.mkdirSync("ui-report", { recursive: true });
const browser = await chromium.launch();
const context = await browser.newContext({ viewport: { width: 1366, height: 900 } });   // axe needs a page from a context
const page = await context.newPage();
const report = [];
const speed = [];
let failed = 0;
for (const path of PAGES) {
  const name = path || "home";
  const t0 = Date.now();
  await page.goto(`${BASE}/${path}`, { waitUntil: "domcontentloaded", timeout: 120000 });
  const first = await page.waitForSelector(FIRST, { timeout: 120000 }).then(() => Date.now() - t0).catch(() => null);
  await page.waitForLoadState("networkidle", { timeout: 120000 }).catch(() => {});
  await page.waitForSelector("[data-testid='stMain']", { timeout: 120000 });
  await page.waitForFunction(() => !document.querySelector("[data-testid='stStatusWidget']"), null, { timeout: 120000 }).catch(() => {});
  const done = Date.now() - t0;
  const slow = first === null || first > FIRST_BUDGET_MS || done > DONE_BUDGET_MS;
  speed.push({ page: name, first_content_ms: first, done_ms: done, over_budget: slow });
  const exceptions = await page.locator("[data-testid='stException']").count();
  await page.screenshot({ path: `ui-report/${name}.png`, fullPage: true });
  const axe = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa"]).analyze();
  const critical = axe.violations.filter((v) => v.impact === "critical");
  report.push({ page: name, exceptions, violations: axe.violations.map((v) => ({ id: v.id, impact: v.impact, nodes: v.nodes.length, help: v.help })) });
  console.log(`${name}: ${exceptions} exceptions, ${axe.violations.length} axe findings (${critical.length} critical), `
              + `first content ${first === null ? "never" : (first / 1000).toFixed(1) + " s"}, done ${(done / 1000).toFixed(1)} s${slow ? " OVER BUDGET" : ""}`);
  if (exceptions || critical.length || slow) failed++;
}
fs.writeFileSync("ui-report/axe.json", JSON.stringify(report, null, 2));
fs.writeFileSync("ui-report/speed.json", JSON.stringify({ first_budget_ms: FIRST_BUDGET_MS, done_budget_ms: DONE_BUDGET_MS, pages: speed }, null, 2));
if (process.env.GITHUB_STEP_SUMMARY) {
  const rows = speed.map((s) => `| ${s.page} | ${s.first_content_ms === null ? "never" : (s.first_content_ms / 1000).toFixed(1)} | ${(s.done_ms / 1000).toFixed(1)} | ${s.over_budget ? "over" : "ok"} |`);
  fs.appendFileSync(process.env.GITHUB_STEP_SUMMARY, ["### Page speed (s)", `Budget: first content ${FIRST_BUDGET_MS / 1000} s, done ${DONE_BUDGET_MS / 1000} s`, "",
    "| Page | First content | Done | |", "|---|---|---|---|", ...rows, ""].join(String.fromCharCode(10)));
}
await browser.close();
if (failed) { console.error(`${failed} pages failed`); process.exit(1); }
