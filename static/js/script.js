// Basic front-end interactions for FRAS – Face Recognition Attendance System

document.addEventListener("DOMContentLoaded", () => {
  // Close flash messages
  document.querySelectorAll(".flash-close").forEach((btn) => {
    btn.addEventListener("click", () => {
      const parent = btn.closest(".flash");
      if (parent) parent.remove();
    });
  });

  // Auto-fade flash messages
  setTimeout(() => {
    document.querySelectorAll(".flash").forEach((el) => {
      el.style.opacity = "0";
      el.style.transition = "opacity 300ms ease-out, transform 300ms ease-out";
      el.style.transform = "translateY(-4px)";
      setTimeout(() => el.remove(), 320);
    });
  }, 4500);

  // Link helpers
  document.querySelectorAll("[data-nav]").forEach((el) => {
    el.addEventListener("click", () => {
      const target = el.getAttribute("data-nav");
      if (!target) return;
      window.location.href = target;
    });
  });
});

