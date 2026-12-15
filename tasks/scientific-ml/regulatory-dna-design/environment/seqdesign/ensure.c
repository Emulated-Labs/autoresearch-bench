/*
 * seqdesign-ensure: start the root-owned scoring daemon from any uid, idempotently.
 *
 * Why this exists. The daemon must run as root (it holds the activity weights, which the agent
 * must not read, and the session counter, which the agent must not write), but nothing that runs
 * as root inside a live task container is under the task's control:
 *
 *   - the image's ENTRYPOINT runs as the image USER, which is `agent`;
 *   - harbor's modal environment replaces ENTRYPOINT with a keepalive command outright, so on that
 *     venue the entrypoint never runs at all;
 *   - harbor's healthcheck and setup execs run with no explicit user before the agent phase.
 *
 * Without this, no socket exists in the agent phase at all and every oracle call raises
 * OracleUnavailable.
 *
 * The escalation is deliberately the narrowest possible: no arguments are read, no environment is
 * forwarded, and the only thing exec'd is a fixed absolute path that the agent uid cannot write.
 * Starting the daemon is idempotent and is exactly what the task wants to happen anyway.
 *
 * Venue notes. Modal drops the image's USER instruction outright ("Skipping USER instruction, it
 * is unsupported by Modal container images") and runs sandbox execs as root, so on that venue the
 * suid bit is not needed, since the task.toml healthcheck already runs as root.
 * It would not work there either. A Modal sandbox runs every process with no_new_privs set, so
 * the bit gives another uid nothing, setuid(0) is refused and this program returns 126, and it
 * returns 126 the same way while Modal builds the image. That is why check_agent_image.py takes
 * exit 126 from the agent shape as a note about where it runs and still requires the bit itself
 * plus the root shape.
 */
#include <unistd.h>

int main(void)
{
    char *const argv[] = {"sh", "/opt/seqdesign/start.sh", 0};
    /* A setuid binary keeps the caller's real uid; the daemon must not inherit the agent's. */
    if (setgid(0) != 0 || setuid(0) != 0)
        return 126;
    char *const envp[] = {"PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", 0};
    execve("/bin/sh", argv, envp);
    return 127;
}
