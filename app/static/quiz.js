// The quiz page's extras: the countdown timer, answering without reloading the
// page, and keyboard shortcuts. The page also works without this script, using
// ordinary forms; the server checks every answer and the time limit either way.
(function () {
  "use strict";

  var NO_ANSWER = -1; // sent when the timer runs out (matches game_state.NO_ANSWER)
  var area = document.getElementById("question-area");
  var form = document.getElementById("answer-form");
  var timer = document.getElementById("timer");
  var ticking = null;
  var sending = false;

  // ---- timer ---------------------------------------------------------------

  function startTimer() {
    if (!form || !timer) return;
    var limit = parseFloat(timer.dataset.timeLimit);
    var deadline = performance.now() + parseFloat(timer.dataset.secondsLeft) * 1000;
    var fill = timer.querySelector(".timer-fill");
    var text = document.getElementById("timer-seconds");

    function tick() {
      var left = Math.max(0, (deadline - performance.now()) / 1000);
      fill.style.width = (100 * left / limit) + "%";
      text.textContent = Math.ceil(left);
      timer.classList.toggle("timer-warn", left <= limit / 2);
      timer.classList.toggle("timer-danger", left <= limit / 4);
      if (left <= 0) {
        stopTimer();
        send(NO_ANSWER);
      }
    }
    tick();
    ticking = setInterval(tick, 100);
  }

  function stopTimer() {
    clearInterval(ticking);
    ticking = null;
  }

  // ---- answering without reloading ----------------------------------------

  function send(choice) {
    if (sending || !form) return;
    sending = true;
    stopTimer();
    form.classList.add("is-sending");
    var question = parseInt(form.querySelector("[name=question]").value, 10);

    fetch(form.dataset.api, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      credentials: "same-origin",
      body: JSON.stringify({ question: question, choice: choice })
    })
      .then(function (response) {
        return response.json().then(function (data) {
          return { ok: response.ok, data: data };
        });
      })
      .then(function (result) {
        if (!result.ok) {
          // e.g. the game ended or the question changed: let the server show the right page
          window.location.href = result.data.redirect || window.location.href;
          return;
        }
        showFeedback(result.data);
      })
      .catch(function () {
        // Network problem: reload, and the server shows whatever it recorded.
        window.location.reload();
      });
  }

  function showFeedback(data) {
    area.innerHTML = data.html;
    form = null;
    if (timer) timer.hidden = true;
    document.getElementById("score").textContent = data.score;
    document.getElementById("answered").textContent = data.answered;
    var progress = document.getElementById("progress");
    progress.setAttribute("aria-valuenow", data.progress);
    progress.querySelector(".progress-fill").style.width = data.progress + "%";
    var next = document.getElementById("next-button");
    if (next) next.focus();
  }

  if (form) {
    form.querySelectorAll("button[name=choice]").forEach(function (button) {
      button.addEventListener("click", function (event) {
        event.preventDefault(); // use fetch instead of the normal form
        send(parseInt(button.value, 10));
      });
    });
  }

  // ---- keyboard shortcuts --------------------------------------------------

  document.addEventListener("keydown", function (event) {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    var key = event.key.toLowerCase();
    var index = "1234".indexOf(key);
    if (index === -1) index = "abcd".indexOf(key);

    if (index !== -1 && key.length === 1 && form && !sending) {
      var button = form.querySelector('button[name=choice][value="' + index + '"]');
      if (button) {
        event.preventDefault();
        button.click();
      }
    } else if (event.key === "Enter") {
      var next = document.getElementById("next-button");
      if (next && document.activeElement !== next) {
        event.preventDefault();
        next.click();
      }
    }
  });

  // Coming back with the browser's back button can show an out-of-date copy
  // of the page (with a stopped timer), so fetch a fresh one from the server.
  window.addEventListener("pageshow", function (event) {
    if (event.persisted) window.location.reload();
  });

  startTimer();
})();
