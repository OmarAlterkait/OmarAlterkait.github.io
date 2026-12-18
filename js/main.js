/* Assemble the email address at runtime so it never appears in the page
   source, which is what basic scraper bots read. */
(function () {
  const user = ['omar', 'alterkait'].join('.');
  const domain = ['tufts', 'edu'].join('.');
  const address = user + '@' + domain;
  document.querySelectorAll('.js-email').forEach((el) => {
    el.setAttribute('href', 'mailto:' + address);
    if (el.classList.contains('js-email-text')) el.textContent = address;
  });
})();

/* The background visualization lives in js/bg-drift.js. */
