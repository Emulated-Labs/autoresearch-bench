module github.com/aurora-mesh/control

go 1.24

require (
	github.com/aurora-mesh/api v0.0.0
	github.com/aurora-mesh/policy-sdk v0.0.0
)

replace github.com/aurora-mesh/api => ../api
replace github.com/aurora-mesh/policy-sdk => ../policy-sdk
