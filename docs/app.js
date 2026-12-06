(function () {
    const mobileNavToggle = document.getElementById("mobileNavToggle");
    const mobileNavDrawer = document.getElementById("mobileNavDrawer");

    if (mobileNavToggle && mobileNavDrawer) {
        mobileNavToggle.addEventListener("click", () => {
            const nextHidden = !mobileNavDrawer.hidden;
            mobileNavDrawer.hidden = nextHidden;
            mobileNavToggle.setAttribute("aria-expanded", String(!nextHidden));
        });

        mobileNavDrawer.querySelectorAll("a").forEach(link => {
            link.addEventListener("click", () => {
                mobileNavDrawer.hidden = true;
                mobileNavToggle.setAttribute("aria-expanded", "false");
            });
        });
    }
})();
