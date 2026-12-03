#!/bin/bash
# 把 Raspberry Pi 的 wlan0 改成 Wi-Fi 熱點 (AP),手機連上後開 http://192.168.4.1/ 觸發錄影。
# 用法 (在 Pi 上): sudo bash setup_hotspot.sh [SSID] [密碼]
# 還原成連 FIH-Free:  sudo bash setup_hotspot.sh --revert
set -e
SSID="${1:-EgoCap}"
PSK="${2:-egocap123}"
CON=egocap-ap

if [ "$1" = "--revert" ]; then
    nmcli con modify "$CON" connection.autoconnect no || true
    nmcli con down "$CON" || true
    nmcli con modify FIH-Free connection.autoconnect yes
    nmcli con up FIH-Free
    exit 0
fi

[ ${#PSK} -ge 8 ] || { echo "密碼至少 8 個字元"; exit 1; }

nmcli con delete "$CON" 2>/dev/null || true
nmcli con add type wifi ifname wlan0 con-name "$CON" ssid "$SSID" \
    connection.autoconnect yes connection.autoconnect-priority 100 \
    802-11-wireless.mode ap 802-11-wireless.band bg 802-11-wireless.channel 6 \
    802-11-wireless.powersave 2 \
    wifi-sec.key-mgmt wpa-psk wifi-sec.psk "$PSK" wifi-sec.proto rsn \
    wifi-sec.pairwise ccmp wifi-sec.group ccmp wifi-sec.pmf disable \
    ipv4.method shared ipv4.addresses 192.168.4.1/24 ipv6.method disabled

# 其他 wlan0 用的連線不要自動連,避免把熱點搶走
for c in FIH-Free netplan-wlan0-A; do
    nmcli con modify "$c" connection.autoconnect no 2>/dev/null || true
done

# 熱點內的 DNS: http://egocap.lan/ 也能開
mkdir -p /etc/NetworkManager/dnsmasq-shared.d
echo 'address=/egocap.lan/192.168.4.1' > /etc/NetworkManager/dnsmasq-shared.d/egocap.conf

nmcli con up "$CON"
sleep 2
nmcli -t dev status
ip -br a show wlan0
echo "熱點 SSID=$SSID 密碼=$PSK  ->  手機開 http://192.168.4.1/"
