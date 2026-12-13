#!/usr/bin/env bash
# Allow this VM's published container ports ONLY from the FraudGuard VMs' private IPs (and the VM itself).
#   sudo bash deploy/firewall.sh <role>      e.g. kafka | stream | data
# Docker publishes ports through iptables and bypasses ufw, so the rule goes into Docker's DOCKER-USER
# chain. conntrack's original destination port is used because Docker has already translated the port
# (e.g. host 9094 -> container 9092) when DOCKER-USER sees the packet.
# Installed as a systemd service, so it is re-applied after every reboot.
set -euo pipefail
ROLE="${1:?usage: sudo bash deploy/firewall.sh <kafka|stream|data>}"
DIR="$(cd "$(dirname "$0")" && pwd)/out/$ROLE"
PORTS=$(cat "$DIR/firewall.ports")
IPS=$(cat "$DIR/cluster.ips")

iptables -N DOCKER-USER 2>/dev/null || true
iptables -N FRAUDGUARD 2>/dev/null || iptables -F FRAUDGUARD
iptables -A FRAUDGUARD -m conntrack --ctstate ESTABLISHED,RELATED -j RETURN
iptables -A FRAUDGUARD -s 127.0.0.0/8 -j RETURN
iptables -A FRAUDGUARD -s 172.16.0.0/12 -j RETURN          # Docker's own networks
for ip in $IPS; do iptables -A FRAUDGUARD -s "$ip" -j RETURN; done
iptables -A FRAUDGUARD -j DROP

for p in $PORTS; do
  rule=(-p tcp -m conntrack --ctorigdstport "$p" --ctdir ORIGINAL -j FRAUDGUARD)
  iptables -C DOCKER-USER "${rule[@]}" 2>/dev/null || iptables -I DOCKER-USER 1 "${rule[@]}"
done
echo "firewall: ports [$PORTS] reachable only from: $(echo $IPS | tr '\n' ' ')"

# re-apply at boot (after Docker has created its chains)
if [ ! -f /etc/systemd/system/fraudguard-firewall.service ]; then
  cat > /etc/systemd/system/fraudguard-firewall.service <<UNIT
[Unit]
Description=FraudGuard: restrict published ports to the cluster's private IPs
After=docker.service
Requires=docker.service

[Service]
Type=oneshot
ExecStart=/bin/bash $(cd "$(dirname "$0")" && pwd)/firewall.sh $ROLE
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
UNIT
  systemctl daemon-reload
  systemctl enable fraudguard-firewall.service >/dev/null 2>&1 || true
fi
