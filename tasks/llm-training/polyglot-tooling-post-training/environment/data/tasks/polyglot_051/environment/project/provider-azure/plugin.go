package azure
import ("github.com/spf13/cobra"; "example.com/strata/sdk")
func Register(r *cobra.Command) { p:=&cobra.Command{Use:"azure",Short:"Azure infrastructure"}; p.AddCommand(sdk.Leaf("deploy","Deploy resource group",map[string]string{"subscription":"Subscription ID","location":"Cloud location"}),sdk.Leaf("what-if","Preview changes",map[string]string{"resource-group":"Resource group","template":"Template path"})); r.AddCommand(p) }
