package generator
import ("os"; "path/filepath"; "strings"; "sort"; "github.com/spf13/cobra"; "github.com/spf13/pflag"; "example.com/strata/core"; aws "example.com/strata/provider-aws"; azure "example.com/strata/provider-azure")
func Graph(plugins string)*cobra.Command { r:=core.Root(); for _,p:=range strings.Split(plugins,","){switch p {case "aws": aws.Register(r);case "azure":azure.Register(r);case "":default: panic("unknown plugin: "+p)}};return r }
func Generate(dir,plugins string) error {
 r:=Graph(plugins); os.MkdirAll(filepath.Join(dir,"completions"),0755);os.MkdirAll(filepath.Join(dir,"docs"),0755)
 for _,sh:=range []string{"bash","zsh","fish"} { f,e:=os.Create(filepath.Join(dir,"completions","strata."+sh));if e!=nil{return e}; switch sh {case "bash":e=r.GenBashCompletion(f);case "zsh":e=r.GenZshCompletion(f);case "fish":e=r.GenFishCompletion(f,true)};f.Close();if e!=nil{return e} }
 var lines []string; var walk func(*cobra.Command);walk=func(c *cobra.Command){ if c.Hidden{return}; line:=c.CommandPath()+" — "+c.Short;c.LocalNonPersistentFlags().VisitAll(func(f *pflag.Flag){line+=" --"+f.Name});lines=append(lines,line);for _,sub:=range c.Commands(){walk(sub)} }; walk(r);sort.Strings(lines)
 return os.WriteFile(filepath.Join(dir,"docs","commands.txt"),[]byte(strings.Join(lines,"\n")+"\n"),0644)
}
