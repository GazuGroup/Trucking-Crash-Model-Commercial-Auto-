// Drop zone for the list upload form.
(function () {
  const zone = document.getElementById("dropzone");
  const input = document.getElementById("file-input");
  const chosen = document.getElementById("file-chosen");
  const dots = document.getElementById("dots");
  if (!zone || !input) return;

  function formatSize(bytes) {
    return bytes < 1024 * 1024 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${(bytes / 1024 / 1024).toFixed(1)} MB`;
  }

  function refresh() {
    const file = input.files[0];
    chosen.hidden = !file;
    zone.hidden = !!file;
    dots.disabled = !!file;
    if (file) {
      document.getElementById("file-name").textContent = file.name;
      document.getElementById("file-size").textContent = formatSize(file.size);
    }
  }

  input.addEventListener("change", refresh);

  ["dragenter", "dragover"].forEach((type) =>
    zone.addEventListener(type, (event) => {
      event.preventDefault();
      zone.classList.add("dragging");
    })
  );
  ["dragleave", "drop"].forEach((type) =>
    zone.addEventListener(type, (event) => {
      event.preventDefault();
      zone.classList.remove("dragging");
    })
  );
  zone.addEventListener("drop", (event) => {
    if (!event.dataTransfer.files.length) return;
    const transfer = new DataTransfer();
    transfer.items.add(event.dataTransfer.files[0]);
    input.files = transfer.files;
    refresh();
  });

  document.getElementById("file-clear").addEventListener("click", () => {
    input.value = "";
    refresh();
  });

  document.getElementById("screen-form").addEventListener("submit", (event) => {
    if (!input.files.length && !dots.value.trim()) {
      event.preventDefault();
      event.stopImmediatePropagation();
      dots.focus();
    }
  }, true);

  refresh();
})();
