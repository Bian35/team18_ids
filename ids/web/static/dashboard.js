// A new selection stays pending until the user clicks Analyse file.
const demo = document.querySelector("#demo");
const csvFile = document.querySelector("#csv-file");
const analyse = document.querySelector("#analyse");
const pending = document.querySelector("#pending");
const analysis = document.querySelector("#analysis");
const exportLink = document.querySelector("#export");

// Update the form without sending a request.
function showSelection() {
  // Show the local filename or the filename associated with the selected preset.
  const name = csvFile.files[0]?.name || demo.selectedOptions[0]?.dataset.file;
  document.querySelector("#pending-file").textContent = name || "No file selected";
  document.querySelector("#pending-message").textContent = name
    ? "Ready to analyse. Click Analyse file to run the model."
    : "Choose a demo or upload a CSV from your computer.";
  pending.hidden = false;
  analyse.disabled = !name;
  // Hide the previous result and its download link when the selection changes.
  if (analysis) analysis.hidden = true;
  if (exportLink) exportLink.hidden = true;
}

// Choosing a preset clears the upload, and choosing a file clears the preset.
demo.addEventListener("change", () => {
  csvFile.value = "";
  showSelection();
});

csvFile.addEventListener("change", () => {
  if (csvFile.files.length) demo.value = "";
  showSelection();
});

if (!analysis) showSelection();
else analyse.disabled = !demo.value;

// Filter alerts by record number.
const search = document.querySelector("#search");
const noMatch = document.querySelector("#no-match");

function filterAlerts() {
  // Accept both 17 and #17. Filtering changes only the visible table rows.
  const wanted = search.value.trim().replace("#", "");
  let visibleRows = 0;
  for (const row of document.querySelectorAll("tr[data-record]")) {
    // A partial number matches every record containing those digits.
    const matches = wanted === "" || row.dataset.record.includes(wanted);
    row.hidden = !matches;
    if (matches) visibleRows += 1;
  }
  // Show the search message only when alerts exist but none match the filter.
  const hasAlerts = document.querySelectorAll("tr[data-record]").length > 0;
  noMatch.hidden = !hasAlerts || visibleRows > 0;
}

search?.addEventListener("input", filterAlerts);

// Size each segment using the number of flows in that class.
for (const segment of document.querySelectorAll(".segment[data-value]")) {
  segment.style.flexGrow = segment.dataset.value;
}

// Share one tooltip across the chart and matrix.
const tooltip = document.createElement("div");
tooltip.className = "tooltip";
tooltip.hidden = true;
document.body.append(tooltip);

// Convert viewport coordinates to page coordinates so the tooltip follows the page scroll
// position.
function showTooltip(event) {
  const target = event.currentTarget;
  const box = target.getBoundingClientRect();
  tooltip.textContent = target.dataset.tip;
  tooltip.style.left = `${box.left + box.width / 2 + window.scrollX}px`;
  tooltip.style.top = `${box.top + window.scrollY}px`;
  tooltip.hidden = false;
}

function hideTooltip() {
  tooltip.hidden = true;
}

// Show the same details on pointer hover and keyboard focus.
for (const element of document.querySelectorAll("[data-tip]")) {
  element.tabIndex = 0;
  element.addEventListener("pointerenter", showTooltip);
  element.addEventListener("focus", showTooltip);
  element.addEventListener("pointerleave", hideTooltip);
  element.addEventListener("blur", hideTooltip);
}
