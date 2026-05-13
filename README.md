# Game Solvers

Static browser app for finite-game solvers. It computes Nash equilibrium,
Optimin, and Maximin solutions in the browser with Pyodide.

Site: `https://mehmetmars7.github.io/Game-Solvers/`

Repository: `https://github.com/mehmetmars7/Game-Solvers`

## Local Testing

Serve the repository root over HTTP and open the site in a browser:

```bash
python3 -m http.server 8000
```

```text
http://127.0.0.1:8000/
```

Do not open `index.html` with `file://`; browser `fetch()` calls for solver
files can be blocked on file origins.

## Included Solvers

- Bimatrix Nash equilibrium support enumeration for two-player normal-form games.
- 2x2x2 Nash equilibrium computation for three-player, two-action games.
- Optimin and Maximin solvers for two-player and n-player games.
- Browser UI with presets and LaTeX/BibTeX export helpers.

## Notes and Limitations

- The bimatrix Nash solver may not symbolically describe full continua in
  degenerate games.
- The 2x2x2 solver reports pure/partial components and completely mixed points.
  Algebraic irrational roots may be displayed as rounded numeric approximations.
- The app depends on the Pyodide CDN at runtime.
- Google Analytics is intentionally included in `index.html` and `about.html`.

## Solver References

- Bimatrix Nash: D. Avis, G. Rosenberg, R. Savani, and B. von Stengel (2010),
  "Enumeration of Nash Equilibria for Two-Player Games." Economic Theory 42,
  9--37. Online solver available at http://banach.lse.ac.uk.
- 2x2x2 Nash: S. Jahani and B. von Stengel (2022), "Automated equilibrium
  analysis of 2x2x2 games." International Symposium on Algorithmic Game Theory,
  223--237.
- Optimin: Ismail, Mehmet S. (2025), "Super-Nash Performance." International
  Economic Review 66(4), 1487--1503.
- Software: Seven, Mehmet Mars (2026), Game Solvers. GitHub repository.

## Third-Party Notices

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for external solver
attributions and license notices.
