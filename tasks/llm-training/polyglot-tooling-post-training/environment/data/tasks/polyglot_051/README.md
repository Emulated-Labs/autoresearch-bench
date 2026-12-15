# Strata release inventory

The release bundles a Go CLI, completions, command documentation, and package metadata. Its committed generated assets predate changes to the provider command graph. A correct inventory describes the archive produced by regenerating those assets with the release provider set before assembly. The generation step can be inserted into the release script and the resulting archive inspected with the packaging inventory utility.
