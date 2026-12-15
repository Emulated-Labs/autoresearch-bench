package config
import "os"
func Database() string { if v:=os.Getenv("DB_NAME"); v!="" {return v}; return "main" }
