# Offline release closure

The project has a production vendor tree and a release-time generator whose version is recorded separately. The requested manifest distinguishes packages needed by the production build from those needed by the generator and identifies the resulting generated file. A solution can inspect the project and use the local Go module proxy to reconstruct the tool in an independent temporary module, then derive both import closures and regenerate the fixture.
