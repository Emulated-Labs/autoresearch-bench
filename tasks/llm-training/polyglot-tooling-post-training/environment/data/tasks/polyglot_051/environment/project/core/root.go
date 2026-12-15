package core
import ("github.com/spf13/cobra"; "example.com/strata/sdk")
func Root() *cobra.Command {
 r:=&cobra.Command{Use:"strata",Short:"Manage infrastructure deployments",SilenceUsage:true}
 r.PersistentFlags().String("profile","default","Configuration profile")
 r.AddCommand(sdk.Leaf("plan","Preview deployment",map[string]string{"environment":"Target environment","out":"Write plan"}),sdk.Leaf("apply","Apply deployment",map[string]string{"plan":"Plan file","parallelism":"Worker limit"}),sdk.Leaf("inspect","Inspect state",map[string]string{"format":"Output format"}))
 return r
}
