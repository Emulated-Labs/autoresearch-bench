module github.com/aurora-mesh/examples

go 1.24

require (
	github.com/aurora-mesh/policy-sdk v0.0.0
	github.com/aurora-mesh/provider-cloud v0.0.0
	github.com/aurora-mesh/provider-local v0.0.0
)

replace github.com/aurora-mesh/policy-sdk => ../policy-sdk
replace github.com/aurora-mesh/provider-cloud => ../provider-cloud
replace github.com/aurora-mesh/provider-local => ../provider-local
