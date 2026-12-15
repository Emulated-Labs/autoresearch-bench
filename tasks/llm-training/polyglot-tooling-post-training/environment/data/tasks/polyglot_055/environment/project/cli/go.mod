module example.org/lantern/cli

go 1.19

require example.org/lantern/sdk v0.0.0
replace example.org/lantern/sdk => ../sdk

require example.org/lantern/provider-cloud v0.0.0
replace example.org/lantern/provider-cloud => ../provider-cloud

require example.org/lantern/provider-local v0.0.0
replace example.org/lantern/provider-local => ../provider-local

require example.org/lantern/policy v0.0.0
replace example.org/lantern/policy => ../policy
