package sdk
import "github.com/spf13/cobra"
func Leaf(name, help string, flags map[string]string) *cobra.Command {
 c:=&cobra.Command{Use:name, Short:help, Run:func(cmd *cobra.Command,args []string){ cmd.Println(help) }}
 for k,v:=range flags { c.Flags().String(k,"",v) }; return c
}
