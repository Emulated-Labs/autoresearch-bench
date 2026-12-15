module example.org/northstar/cmd

go 1.23.1

require (
 example.org/northstar/sdk v0.0.0
 example.org/northstar/protocol v1.2.0
)
replace example.org/northstar/sdk => ../sdk
replace example.org/northstar/protocol => ../third_party/protocol
