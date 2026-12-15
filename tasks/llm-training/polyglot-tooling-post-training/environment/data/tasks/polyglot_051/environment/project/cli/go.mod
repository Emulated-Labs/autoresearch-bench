module example.com/strata/cli

go 1.23

require github.com/spf13/cobra v1.8.1
require example.com/strata/core v0.0.0
replace example.com/strata/core => ../core
require example.com/strata/provider-aws v0.0.0
replace example.com/strata/provider-aws => ../provider-aws
require example.com/strata/provider-azure v0.0.0
replace example.com/strata/provider-azure => ../provider-azure
require example.com/strata/generator v0.0.0
replace example.com/strata/generator => ../generator
