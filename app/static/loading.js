// Shows a "Generating your quiz..." message while the server makes a quiz,
// and stops a second click from starting a second quiz.
// Used by any form with class "generates-quiz".
document.querySelectorAll("form.generates-quiz").forEach(function (form) {
  var status = document.getElementById(form.dataset.status);
  var sent = false;

  form.addEventListener("submit", function (event) {
    if (sent) {
      event.preventDefault(); // already generating: ignore extra clicks
      return;
    }
    sent = true;
    form.classList.add("is-loading");
    if (status) status.hidden = false;
  });

  // Coming back with the browser's back button can restore the page as it was
  // (still "loading"), so reset it.
  window.addEventListener("pageshow", function () {
    sent = false;
    form.classList.remove("is-loading");
    if (status) status.hidden = true;
  });
});
