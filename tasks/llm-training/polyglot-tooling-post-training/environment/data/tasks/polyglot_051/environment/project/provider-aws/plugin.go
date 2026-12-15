package aws
import ("github.com/spf13/cobra"; "example.com/strata/sdk")
func Register(r *cobra.Command) { p:=&cobra.Command{Use:"aws",Short:"Amazon infrastructure"}; p.AddCommand(sdk.Leaf("deploy","Deploy stack",map[string]string{"region":"Cloud region","role-arn":"Execution role"}),sdk.Leaf("drift","Detect drift",map[string]string{"stack":"Stack name","include-nested":"Include nested stacks"})); r.AddCommand(p) }
