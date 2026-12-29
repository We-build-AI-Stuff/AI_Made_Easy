import { expect, test } from "@playwright/test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileMenu } from "./helpers";

test.beforeEach(async ({ page }) => {
  await page.goto("/");
  await expect(page.getByPlaceholder(/Search \d{3} blocks/)).toBeVisible();
  await expect(page.locator(".block-node").first()).toBeVisible();
});

test("loads the example design and validates it", async ({ page }) => {
  await expect(page.getByTestId("status")).toHaveText("No problems");
  await expect(page.getByTestId("design-kind")).toHaveText(
    "Neural network · Multi-class classification");
  await expect(page.locator(".block-node")).toHaveCount(18);
  await expect(page.locator(".react-flow__edge-text").first()).toContainText("[");
});

test("drag a block from the library onto the canvas", async ({ page }) => {
  const before = await page.locator(".block-node").count();
  await page.getByPlaceholder(/Search/).fill("dense");
  await page.getByTestId("lib-core.dense").dragTo(page.getByTestId("canvas"), {
    targetPosition: { x: 300, y: 80 },
  });
  await expect(page.locator(".block-node")).toHaveCount(before + 1);
  // an unconnected layer is reported by live validation
  await expect(page.getByTestId("status")).not.toHaveText("No problems");
  await expect(page.getByTestId("problems")).toContainText(/Dense|dense|not connected|input/i);
  // the new block is selected: edit a parameter in the inspector
  await page.locator("#param-units").fill("42");
  await page.locator("#param-units").press("Enter");
  await expect(page.locator(".block-node.selected")).toContainText("units 42");
});

test("code preview and pages", async ({ page }) => {
  await page.getByRole("button", { name: "Code" }).click();
  await expect(page.getByTestId("code-view")).toContainText("class");
  await page.getByRole("button", { name: "Experiments" }).click();
  await expect(page.getByTestId("experiments-page")).toBeVisible();
  await page.getByRole("button", { name: "Models" }).click();
  await expect(page.getByTestId("models-page")).toContainText("Model registry");
  await page.getByRole("button", { name: "Data" }).click();
  await expect(page.getByTestId("data-page")).toContainText("Torchvision");
});

test("open an example from the Open dialog", async ({ page }) => {
  await fileMenu(page, "open-project");
  await page.getByTestId("sample-iris_mlp.json").click();
  await expect(page.getByLabel("Project name").first()).toHaveValue("iris_mlp");
  await expect(page.getByTestId("status")).toHaveText("No problems");
});

test("saved projects show their family and task", async ({ page, request }) => {
  const sample = await (await request.get("/api/samples/student_network.json")).json();
  expect((await request.put("/api/projects/e2e_kinds", { data: sample })).ok()).toBeTruthy();
  try {
    await fileMenu(page, "open-project");
    const row = page.locator(".issue", { hasText: "e2e_kinds" });
    await expect(row.locator(".chip").first()).toHaveText("Graphical model");
    await expect(row.locator(".chip").nth(1)).toHaveText("Probabilistic inference");
  } finally {
    await request.delete("/api/projects/e2e_kinds");
  }
});

test("summary shows costs and checks the resource budget", async ({ page }) => {
  await page.getByRole("button", { name: "Summary" }).click();
  await expect(page.getByTestId("cost-tiles")).toContainText("FLOPs");
  await page.getByLabel("Target device").selectOption("raspberry_pi_5");
  await expect(page.getByTestId("memory-bar")).toContainText("/ 6 GB");
  await page.getByLabel("Max training memory").fill("0.001");
  await expect(page.getByTestId("memory-bar")).toHaveClass(/over/);
  await expect(page.getByTestId("problems")).toContainText("Training needs about");
});

test("vision sample: detection design with box-aware pipeline", async ({ page }) => {
  await fileMenu(page, "open-project");
  await page.getByTestId("sample-shapes_detection.json").click();
  await expect(page.getByTestId("design-kind")).toHaveText("Neural network · Object detection");
  await expect(page.getByTestId("status")).toHaveText("No problems");
  await page.getByRole("button", { name: "Summary" }).click();
  await expect(page.getByTestId("cost-tiles")).toContainText("19.40M");
  await page.getByPlaceholder(/Search/).fill("detector");
  await expect(page.getByTestId("lib-vision.detector")).toBeVisible();
});

test("forecasting and speech samples", async ({ page }) => {
  await fileMenu(page, "open-project");
  await page.getByTestId("sample-demand_forecasting.json").click();
  await expect(page.getByTestId("design-kind")).toHaveText(
    "Neural network · Time-series forecasting");
  await expect(page.getByTestId("status")).toHaveText("No problems");
  await fileMenu(page, "open-project");
  await page.getByTestId("sample-speech_recognition_ctc.json").click();
  await expect(page.getByTestId("design-kind")).toHaveText(
    "Neural network · Speech recognition (CTC)");
  await expect(page.getByTestId("status")).toHaveText("No problems");
  await page.getByPlaceholder(/Search/).fill("mamba");
  await expect(page.getByTestId("lib-seq.mamba")).toBeVisible();
});

test("generative samples", async ({ page }) => {
  await fileMenu(page, "open-project");
  await page.getByTestId("sample-shapes_diffusion.json").click();
  await expect(page.getByTestId("design-kind")).toHaveText(
    "Neural network · Image generation (diffusion)");
  await expect(page.getByTestId("status")).toHaveText("No problems");
  await fileMenu(page, "open-project");
  await page.getByTestId("sample-tiny_gpt.json").click();
  await expect(page.getByTestId("design-kind")).toHaveText("Neural network · Language modeling");
  await expect(page.getByTestId("status")).toHaveText("No problems");
  await page.getByPlaceholder(/Search/).fill("discriminator");
  await expect(page.getByTestId("lib-gen.discriminator")).toBeVisible();
});

test("probabilistic samples and the CPD table editor", async ({ page }) => {
  await fileMenu(page, "open-project");
  await page.getByTestId("sample-student_network.json").click();
  await expect(page.getByTestId("design-kind")).toHaveText(
    "Graphical model · Probabilistic inference");
  await expect(page.getByTestId("status")).toHaveText("No problems");
  await page.locator(".block-node", { hasText: "A, B, C" }).first().click();
  await page.getByTestId("edit-table").click();
  await expect(page.getByTestId("table-editor")).toContainText("P(G | D, I)");
  await expect(page.getByTestId("table-editor")).toContainText("every column sums to 1");
  await page.getByTestId("table-editor").locator("input").first().fill("0.9");
  await expect(page.getByTestId("table-editor")).toContainText("do not sum to 1");
  await page.getByRole("button", { name: "Cancel" }).click();
  for (const [sample, kind] of [
    ["hierarchical_regression.json", "Probabilistic program · Bayesian modeling"],
    ["gp_trend_seasonality.json",
     "Gaussian process · Gaussian-process regression / classification"],
    ["flow_checkerboard_spline.json", "Neural network · Density estimation (normalizing flow)"],
    ["structural_time_series.json", "State-space model · State-space forecasting"],
  ]) {
    await fileMenu(page, "open-project");
    await page.getByTestId(`sample-${sample}`).click();
    await expect(page.getByTestId("design-kind")).toHaveText(kind);
    await expect(page.getByTestId("status")).toHaveText("No problems");
  }
  await page.getByPlaceholder(/Search/).fill("conformal");
  await expect(page.getByTestId("lib-eval.conformal")).toBeVisible();
});

test("graph, tabular, recommender and reinforcement-learning samples", async ({ page }) => {
  for (const [sample, kind] of [
    ["graph_node_classification.json", "Neural network · Node classification"],
    ["graph_classification_gin.json", "Neural network · Graph classification"],
    ["graph_link_prediction.json", "Neural network · Link prediction"],
    ["tabular_ft_transformer.json", "Neural network · Multi-class classification"],
    ["recommender_dlrm.json", "Neural network · Recommendation"],
    ["rl_cartpole_ppo.json", "Neural network · Reinforcement learning"],
  ]) {
    await fileMenu(page, "open-project");
    await page.getByTestId(`sample-${sample}`).click();
    await expect(page.getByTestId("design-kind")).toHaveText(kind);
    // the graph and rl extras may be missing (CI's web job): "needs … not installed" warnings
    await expect(page.getByTestId("status")).toHaveText(
      /^(graph|rl)_/.test(sample) ? /^(No problems|\d+ warning\(s\))$/ : "No problems");
  }
  await page.getByPlaceholder(/Search/).fill("transformer");
  await expect(page.getByTestId("lib-tab.ft_transformer")).toBeVisible();
});

test("new-project wizard: task, demo data, recipes, explanation", async ({ page }) => {
  await fileMenu(page, "new-project");
  await page.getByTestId("task-multiclass").click();
  await page.getByTestId("wizard-next").click();
  await page.getByTestId("wizard-modality").selectOption("image");
  await page.getByTestId("wizard-next").click();
  await page.getByTestId("wizard-next").click();
  await expect(page.getByTestId("recipe-image_transfer")).toBeVisible();
  await expect(page.getByTestId("recipe-image_transfer").getByTestId("download"))
    .toHaveText("⬇ downloads resnet18 · ~47 MB · BSD-3-Clause (torchvision) licence");
  await expect(page.getByTestId("recipe-dinov2_probe").getByTestId("download"))
    .toContainText("facebook/dinov2-small · ~88 MB · apache-2.0 licence");
  await expect(page.getByTestId("recipe-tabular_mlp")).toHaveCount(0);
  await page.getByTestId("recipe-image_cnn").click();
  await page.locator("#knob-stages").fill("3");
  await page.getByTestId("create-design").click();
  await expect(page.getByTestId("status")).toHaveText("No problems");
  await expect(page.getByTestId("design-kind")).toHaveText(
    "Neural network · Multi-class classification");
  await expect(page.locator(".block-node", { hasText: "Conv2D" })).toHaveCount(3);
  await page.getByRole("button", { name: "Why" }).click();
  await expect(page.getByTestId("why")).toContainText("Small CNN recipe");
  await expect(page.getByTestId("why")).toContainText("3×3 filters find local patterns");
});

test("wizard: classic clustering and the LLM tasks", async ({ page, request }) => {
  await fileMenu(page, "new-project");
  await expect(page.getByTestId("task-retrieval_qa")).toBeVisible();
  await page.getByTestId("task-clustering").click();
  await page.getByTestId("wizard-next").click();
  await page.getByTestId("wizard-next").click();
  await page.getByTestId("wizard-next").click();
  await expect(page.getByTestId("recipe-hdbscan")).toBeVisible();
  await page.getByTestId("recipe-kmeans").click();
  await page.getByTestId("create-design").click();
  await expect(page.getByTestId("status")).toHaveText("No problems");
  await expect(page.getByTestId("design-kind")).toHaveText(
    "Classic ML pipeline · Clustering");
  const sample = await (await request.get("/api/samples/classic_random_forest.json")).json();
  expect((await request.put("/api/projects/e2e_classic", { data: sample })).ok()).toBeTruthy();
  try {
    await fileMenu(page, "open-project");
    const row = page.locator(".issue", { hasText: "e2e_classic" });
    await expect(row.locator(".chip").nth(1)).toHaveText("Binary classification");
  } finally {
    await request.delete("/api/projects/e2e_classic");
  }
});

test("wizard: a flow learns the density of your own table", async ({ page }) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "aime-e2e-"));
  const table = path.join(dir, "points.csv");
  const rows = Array.from({ length: 200 }, (_, i) =>
    `${Math.sin(i).toFixed(4)},${Math.cos(i * 0.7).toFixed(4)},${((i * 37) % 11).toFixed(1)}`);
  fs.writeFileSync(table, ["a,b,c", ...rows].join("\n"));
  try {
    await fileMenu(page, "new-project");
    await page.getByTestId("task-density_estimation").click();
    await page.getByTestId("wizard-next").click();
    await page.getByTestId("own-data").check();
    await page.getByTestId("wizard-path").fill(table);
    await page.getByTestId("detect").click();
    await expect(page.getByTestId("facts")).toContainText("200 rows");
    await page.getByTestId("wizard-next").click();
    await page.getByTestId("wizard-next").click();
    await page.getByTestId("recipe-realnvp").click();
    await page.getByTestId("create-design").click();
    await expect(page.getByTestId("status")).toHaveText("No problems");
    await expect(page.getByTestId("design-kind")).toContainText("Density estimation");
    await expect(page.locator(".block-node", { hasText: "Table File" })).toHaveCount(1);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("a pipeline stage expands to show its design inline", async ({ page }) => {
  await fileMenu(page, "open-project");
  await page.getByTestId("sample-pipeline_distill_quantize.json").click();
  await expect(page.getByTestId("expand-train")).toHaveText("▸ digits_teacher · 13 blocks");
  await expect(page.getByTestId("inline-train")).toHaveCount(0);
  await page.getByTestId("expand-train").click();
  const inline = page.getByTestId("inline-train");
  await expect(inline).toContainText("Neural network · Multi-class classification");
  await expect(inline.locator(".inline-block").first()).toContainText("Input[64]");
  await expect(inline.locator(".inline-block", { hasText: "Dense / Linear" })).toHaveCount(3);
  await expect(page.getByTestId("expand-distill")).toContainText("digits_student");
  await page.getByTestId("expand-train").click();               // collapse again
  await expect(page.getByTestId("inline-train")).toHaveCount(0);
});

test("pipeline samples open with the pipeline panel", async ({ page }) => {
  for (const sample of ["pipeline_distill_quantize.json", "pipeline_finetune_prune_ensemble.json"]) {
    await fileMenu(page, "open-project");
    await page.getByTestId(`sample-${sample}`).click();
    await expect(page.getByTestId("design-kind")).toHaveText(
      "Pipeline · Multi-class classification");
    await expect(page.getByTestId("status")).toHaveText("No problems");
  }
  await page.getByRole("button", { name: "Training", exact: true }).click();
  await expect(page.getByTestId("run-pipeline")).toBeEnabled();
  await page.getByRole("button", { name: "Experiments" }).click();
  await page.getByRole("button", { name: "Pipelines" }).click();
  await expect(page.getByTestId("experiments-page")).toContainText(/No pipelines yet|Pipeline/);
});

test("multi-objective AutoML: accuracy against latency, Pareto front", async ({ page }) => {
  test.setTimeout(240_000);
  await fileMenu(page, "new-project");
  await page.getByTestId("task-binary").click();
  await page.getByTestId("wizard-next").click();
  await page.getByTestId("wizard-next").click();
  await page.getByTestId("wizard-next").click();
  await expect(page.getByTestId("recipe-tabular_mlp")).toBeVisible();
  const box = page.getByTestId("start-automl").locator("..");
  await box.locator("input").nth(0).fill("3");                  // trials: one per neural recipe
  await box.locator("input").nth(1).fill("1");                  // epochs
  await page.getByTestId("automl-trade-off").selectOption("latency_ms");
  await page.getByTestId("start-automl").click();
  await expect(page.getByTestId("experiments-page")).toBeVisible();
  await page.getByRole("button", { name: "Sweeps" }).click();
  await expect(page.getByText("+ latency_ms").first()).toBeVisible();
  await page.getByText(/automl_binary/).first().click();
  await expect(async () => {
    await page.getByRole("button", { name: "Refresh" }).click();
    await expect(page.getByTestId("pareto-chart").locator("circle")).toHaveCount(3, { timeout: 2000 });
  }).toPass({ timeout: 200_000 });
  await expect(page.locator("tr[data-pareto]").first()).toContainText("◆");
  // 3.6: which settings mattered — one line per finished trial; importance needs 4
  const insights = page.getByTestId("sweep-insights");
  await expect(insights.getByTestId("parallel-chart").locator("polyline")).toHaveCount(3);
  await expect(insights.getByTestId("importance")).toContainText("at least 4 finished trials");
});

test("wizard rejects an older detection and requires a fresh scan after edits", async ({ page }) => {
  let release!: () => void;
  const delayed = new Promise<void>((resolve) => { release = resolve; });
  await page.route("**/wizard/detect", async (route) => {
    const { path } = route.request().postDataJSON();
    if (path === "first.csv") await delayed;
    await route.fulfill({ json: { source: path, summary: path, details: [], warnings: [],
      classes: [], tasks: ["density_estimation"] } });
  });
  await fileMenu(page, "new-project");
  await page.getByTestId("task-density_estimation").click();
  const next = page.getByTestId("wizard-next");
  await next.click();
  await page.getByTestId("own-data").check();
  const source = page.getByTestId("wizard-path");
  await source.fill("first.csv");
  const started = page.waitForRequest("**/wizard/detect");
  const finished = page.waitForResponse((response) => response.url().endsWith("/wizard/detect")
    && response.request().postDataJSON().path === "first.csv");
  await page.getByTestId("detect").click();
  await started;
  try {
    await source.fill("second.csv");
    await expect(next).toBeDisabled();
    await expect(page.getByRole("button", { name: "3. Budget" })).toBeDisabled();
    await page.getByTestId("detect").click();
    await expect(page.getByTestId("facts")).toContainText("second.csv");
  } finally {
    release();
  }
  await (await finished).finished();
  await expect(page.getByTestId("facts")).toContainText("second.csv");
  await next.click();
  await page.getByRole("button", { name: "Back", exact: true }).click();
  await expect(source).toHaveValue("second.csv");
  await page.locator("#wiz-target").fill("label");
  await expect(page.getByTestId("facts")).toHaveCount(0);
  await expect(next).toBeDisabled();
  await page.getByLabel(/Use demo data/).check();
  await expect(next).toBeEnabled();
});
