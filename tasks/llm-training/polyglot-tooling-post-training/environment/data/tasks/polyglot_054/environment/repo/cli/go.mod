module github.com/aurora-mesh/cli

go 1.24

require (
	github.com/aurora-mesh/api v0.0.0
	github.com/aurora-mesh/control v0.0.0
)

replace github.com/aurora-mesh/api => ../api
replace github.com/aurora-mesh/control => ../control
