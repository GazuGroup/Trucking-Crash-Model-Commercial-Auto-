// Shared behaviour: drawers, user menu, busy state on long-running forms.
(function () {
  const backdrop = document.querySelector(".drawer-backdrop");
  let openDrawer = null;

  function show(drawer) {
    if (openDrawer && openDrawer !== drawer) hide();
    drawer.hidden = false;
    backdrop.hidden = false;
    openDrawer = drawer;
    drawer.querySelector("[data-close-drawer]")?.focus();
  }

  function hide() {
    if (!openDrawer) return;
    openDrawer.hidden = true;
    backdrop.hidden = true;
    openDrawer.dispatchEvent(new CustomEvent("drawer:closed"));
    openDrawer = null;
  }

  window.portalDrawer = { show, hide };

  document.addEventListener("click", (event) => {
    const opener = event.target.closest("[data-open-drawer]");
    if (opener) {
      show(document.getElementById(opener.dataset.openDrawer));
      return;
    }
    if (event.target.closest("[data-close-drawer]") || event.target === backdrop) hide();

    const menu = document.querySelector(".user-menu[open]");
    if (menu && !menu.contains(event.target)) menu.open = false;
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") hide();
  });

  document.querySelectorAll("form[data-busy]").forEach((form) => {
    form.addEventListener("submit", () => {
      form.classList.add("busy");
      form.querySelectorAll("button[type=submit]").forEach((button) => (button.disabled = true));
    });
  });

  document.querySelectorAll("[data-confirm]").forEach((form) => {
    form.addEventListener("submit", (event) => {
      if (!window.confirm(form.dataset.confirm)) event.preventDefault();
    });
  });
})();
