Find the lowest eligible stable module versions that preserve Tidewatch’s geokit exclude, are not retracted, and make the program produce the supplied station results. Do not downgrade the original direct dependencies. Use the least versions satisfying these constraints and the dependencies’ own requirements; prereleases are ineligible. Stationdb must support the selected geokit; update the formatting call if its API changed.

The repository and example station results are in `/app`. The program takes longitude as its sole argument and prints the predicted time.

Write `/app/answer.json` as one JSON object with a `cases` array containing one object named `default`: `{"cases":[{"case":"default","packages":[{"name":"...","version":"...","source":"...","integrity":"..."}]}]}`. List every non-main module in the resulting Go build list, sorted by module path. Each source is `file:///opt/goproxy`; each integrity is the module zip’s `h1:` sum from Go’s module metadata. No other fields or entries belong in the answer.

The offline module proxy is `/opt/goproxy`. Time limit: 30 minutes. Machine: 4 CPUs, 8 GB memory, no GPU, no internet access.
