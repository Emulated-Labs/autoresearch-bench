package cloud
func Scan(account, credential string) string { if credential == "" { return "missing credential" }; return "cloud/"+account+": ok" }
