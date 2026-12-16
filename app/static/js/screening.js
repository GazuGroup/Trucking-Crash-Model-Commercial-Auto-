// Results table for a screened list: server-side paging, sorting and filtering, plus the carrier drawer.
(function () {
  const root = document.getElementById("results");
  if (!root) return;

  const isV2 = root.dataset.v2 === "1";
  const colCount = isV2 ? 9 : 8;
  const state = { page: 1, per_page: 25, sort: "probability", dir: "desc", q: "", category: "", alert: "" };
  const tbody = root.querySelector("tbody");
  const search = document.getElementById("search");
  const categoryFilter = document.getElementById("category-filter");
  const alertFilter = document.getElementById("alert-filter");
  const perPage = document.getElementById("per-page");
  const drawer = document.getElementById("carrier-drawer");
  const drawerBody = document.getElementById("carrier-drawer-body");
  let request = 0;

  const slug = (text) => text.toLowerCase().replace(/ /g, "-");

  function el(tag, props = {}, children = []) {
    const node = document.createElement(tag);
    Object.entries(props).forEach(([key, value]) => {
      if (key === "class") node.className = value;
      else if (key === "text") node.textContent = value;
      else node.setAttribute(key, value);
    });
    children.forEach((child) => node.append(child));
    return node;
  }

  function renderRow(row) {
    const name = el("td", { class: "name-cell" }, [el("div", { class: "name", text: row.legal_name || "Not in census extract" })]);
    if (row.dba_name) name.append(el("div", { class: "sub", text: `DBA ${row.dba_name}` }));
    const cells = [
      el("td", { text: row.dot_id }),
      name,
      el("td", { text: row.phy_state || "—" }),
      el("td", { class: "num", text: `${(Math.floor(row.probability * 1000) / 10).toFixed(1)}%` }),
    ];
    if (isV2) {
      cells.push(el("td", { class: "num", text: row.percentile != null ? Number(row.percentile).toFixed(1) : "—" }));
    }
    cells.push(
      el("td", {}, [el("span", { class: `chip chip-${slug(row.category)}`, text: row.category })]),
      el("td", {}, [el("span", { class: `chip ${row.alert ? "chip-alert" : "chip-none"}`, text: row.alert ? "Review" : "No" })]),
      el("td", { class: "driver-cell", text: row.top_driver }),
      el("td", { class: "num", text: row.crashes_2026_ytd ?? 0 })
    );
  const tr = el("tr", { class: "clickable", tabindex: "0", "data-dot": row.dot_id }, cells);
    return tr;
  }

  function syncControls() {
    root.querySelectorAll("th button[data-sort]").forEach((button) => {
      if (button.dataset.sort === state.sort) button.dataset.dir = state.dir;
      else delete button.dataset.dir;
    });
    document.querySelectorAll("[data-category]").forEach((button) =>
      button.classList.toggle("selected", button.dataset.category === state.category)
    );
    categoryFilter.value = state.category;
    alertFilter.value = state.alert;
  }

  async function load() {
    const id = ++request;
    syncControls();
    const params = new URLSearchParams(state);
    const response = await fetch(`${root.dataset.rowsUrl}?${params}`, { headers: { Accept: "application/json" } });
    if (id !== request) return;
    if (!response.ok) {
      tbody.replaceChildren(el("tr", {}, [el("td", { colspan: colCount, class: "table-empty", text: "Could not load results. Refresh the page or sign in again." })]));
      return;
    }
    const data = await response.json();
    state.page = data.page;
    tbody.replaceChildren(
      ...(data.rows.length
        ? data.rows.map(renderRow)
        : [el("tr", {}, [el("td", { colspan: colCount, class: "table-empty", text: "No carriers match these filters." })])])
    );
    const first = data.total ? (data.page - 1) * data.per_page + 1 : 0;
    const last = Math.min(data.page * data.per_page, data.total);
    document.getElementById("result-count").textContent =
      `Showing ${first.toLocaleString()}–${last.toLocaleString()} of ${data.total.toLocaleString()} carriers`;
    document.getElementById("page-info").textContent = `Page ${data.page.toLocaleString()} of ${data.pages.toLocaleString()}`;
    document.getElementById("prev-page").disabled = data.page <= 1;
    document.getElementById("next-page").disabled = data.page >= data.pages;
  }

  function update(changes) {
    Object.assign(state, changes, changes.page ? {} : { page: 1 });
    load();
  }

  root.querySelectorAll("th button[data-sort]").forEach((button) =>
    button.addEventListener("click", () => {
      const sort = button.dataset.sort;
      const dir = state.sort === sort ? (state.dir === "desc" ? "asc" : "desc") : sort === "probability" || sort === "percentile" || sort === "crashes_2026_ytd" ? "desc" : "asc";
      update({ sort, dir });
    })
  );

  let timer;
  search.addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(() => update({ q: search.value.trim() }), 250);
  });
  categoryFilter.addEventListener("change", () => update({ category: categoryFilter.value }));
  alertFilter.addEventListener("change", () => update({ alert: alertFilter.value }));
  perPage.addEventListener("change", () => update({ per_page: Number(perPage.value) }));
  document.getElementById("prev-page").addEventListener("click", () => update({ page: state.page - 1 }));
  document.getElementById("next-page").addEventListener("click", () => update({ page: state.page + 1 }));
  document.getElementById("clear-filters").addEventListener("click", () => {
    search.value = "";
    update({ q: "", category: "", alert: "" });
  });
  document.querySelectorAll("[data-category]").forEach((button) =>
    button.addEventListener("click", () =>
      update({ category: state.category === button.dataset.category ? "" : button.dataset.category })
    )
  );

  async function openCarrier(dot) {
    drawerBody.replaceChildren(el("p", { class: "muted", text: "Loading…" }));
    window.portalDrawer.show(drawer);
    const response = await fetch(root.dataset.panelUrl.replace("/0/", `/${dot}/`));
    drawerBody.innerHTML = await response.text();
    drawer.querySelector(".drawer-head h2").textContent = `USDOT ${dot}`;
  }

  tbody.addEventListener("click", (event) => {
    const row = event.target.closest("tr[data-dot]");
    if (row) openCarrier(row.dataset.dot);
  });
  tbody.addEventListener("keydown", (event) => {
    const row = event.target.closest("tr[data-dot]");
    if (row && (event.key === "Enter" || event.key === " ")) {
      event.preventDefault();
      openCarrier(row.dataset.dot);
    }
  });

  load();
})();
