# shellcheck shell=bash disable=SC2154,SC2086   # pci and state come from the caller; port lists split
# Link recovery for setup_pcie.sh --rescan, sourced by it (and by tests/test_setup_pcie.py, with
# a fake sysfs and a fake setpci). The caller sets pci (the sysfs PCI bus directory) and state
# (the file that keeps the cards' upstream ports between runs) and provides cards, note and ok.
#
# A JTAG load or an IPROG reconfiguration takes the card off the link; it comes back with the new
# bitstream. Most root ports retrain by themselves and a plain rescan finds the card. On the card host
# (the Haswell PEG root port 00:01.0, 2026-09-28, seen once) rescans found nothing for 5 minutes
# and a warm reboot brought the card back. So rescan_cards first does the plain remove + rescan,
# and only when no card is back does it work on the cards' upstream ports, rescanning after each
# step: Retrain Link (Link Control bit 5), then Link Disable (bit 4) set and cleared, then a
# secondary bus reset (Bridge Control bit 6). A port that retrains by itself is never touched.
# The ports are held in D0 meanwhile: with runtime PM on (power/control "auto", as on the card host) a
# port suspends 100 ms after its last device is removed, and a suspended port trains no link.

relink_tries=8 relink_step=0.25   # after each step: up to 8 rescans, 0.25 s apart
relink_hold=0.1                   # Link Disable and the secondary bus reset held for 0.1 s
bdf_re='^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$'
held=""                           # "port=power/control" pairs to restore
saved_ap=""                       # drivers_autoprobe while a rescan has it off

port_of() {  # the upstream port (bridge) of a device; nothing for a device on a root bus
  local up
  up="$(cd -P "$pci/devices/$1/.." 2>/dev/null && basename "$PWD")" || return 0
  if [[ $up =~ $bdf_re && -e "$pci/devices/$up" ]]; then echo "$up"; fi
}

card_ports() {  # the upstream ports of the cards on the bus, else those recorded by the last rescan
  local b p out=""
  for b in $(cards); do
    p="$(port_of "$b")"
    if [[ -n $p && " $out " != *" $p "* ]]; then out+=" $p"; fi
  done
  if [[ -z $out && -f $state ]]; then
    # shellcheck disable=SC2013   # one port per word
    for p in $(cat "$state"); do
      if [[ $p =~ $bdf_re && -e "$pci/devices/$p" && " $out " != *" $p "* ]]; then out+=" $p"; fi
    done
  fi
  echo $out
}

hold_ports() {  # keep the ports in D0 (runtime PM off) until release_ports
  local p f v
  for p; do
    f="$pci/devices/$p/power/control"
    [[ -w $f ]] || continue
    v="$(cat "$f")"
    if [[ $v != on ]]; then held+=" $p=$v"; echo on > "$f"; fi
  done
}

release_ports() {  # power/control back to what hold_ports found
  local h
  for h in $held; do echo "${h#*=}" > "$pci/devices/${h%%=*}/power/control"; done
  held=""
}

relink_cleanup() {  # on any exit: automatic probing and the ports' power control as they were
  if [[ -n $saved_ap ]]; then echo "$saved_ap" > "$pci/drivers_autoprobe"; saved_ap=""; fi
  release_ports
}

rescan_bus() {  # rescan with the kernel's automatic probing off, so that 8250_pci cannot take a
  # serial-class bitstream before the driver override is set (bind_cards binds it)
  saved_ap="$(cat "$pci/drivers_autoprobe")"
  echo 0 > "$pci/drivers_autoprobe"
  echo 1 > "$pci/rescan"
  echo "$saved_ap" > "$pci/drivers_autoprobe"
  saved_ap=""
}

remove_dev() { echo 1 > "$pci/devices/$1/remove"; }

wait_card() {  # up to relink_tries rescans, relink_step s apart, until a card answers
  local i
  for ((i = 0; i < relink_tries; i++)); do
    sleep "$relink_step"
    rescan_bus
    if [[ -n "$(cards)" ]]; then return 0; fi
  done
  return 1
}

link_state() {  # the port's Link Status, for the log
  local sta cap
  sta="$(setpci -s "$1" CAP_EXP+12.w 2>/dev/null)" || sta=""
  cap="$(setpci -s "$1" CAP_EXP+0c.l 2>/dev/null)" || cap=""
  if [[ -z $sta || -z $cap ]]; then echo "no PCIe capability"; return; fi
  printf 'LnkSta 0x%s: width x%d, training %d, ' "$sta" $(((0x$sta >> 4) & 0x3f)) $(((0x$sta >> 11) & 1))
  if (((0x$cap >> 20) & 1)); then echo "data link $( (((0x$sta >> 13) & 1)) && echo up || echo down)"
  else echo "data link state not reported by the port"; fi
}

relink() {  # no card after a plain rescan: retrain the ports' links, then disable / re-enable
  # them, then reset their secondary buses, rescanning after each step
  local p step what
  command -v setpci >/dev/null || { note "setpci missing (pciutils): cannot retrain the link"; return 1; }
  [[ $# -gt 0 ]] || { note "no upstream port known (the card was not on the bus at this or the last rescan)"; return 1; }
  for step in retrain disable reset; do
    case $step in
      retrain) what="retrain the link (Link Control: Retrain Link)" ;;
      disable) what="disable and re-enable the link (Link Control: Link Disable)" ;;
      reset)   what="secondary bus reset (Bridge Control)" ;;
    esac
    for p; do
      note "$p: $(link_state "$p")"
      note "$p: $what"
      case $step in
        retrain) setpci -s "$p" CAP_EXP+10.w=0020:0020 ;;
        disable) setpci -s "$p" CAP_EXP+10.w=0010:0010; sleep "$relink_hold"
                 setpci -s "$p" CAP_EXP+10.w=0000:0010 ;;
        reset)   setpci -s "$p" BRIDGE_CONTROL=0040:0040; sleep "$relink_hold"
                 setpci -s "$p" BRIDGE_CONTROL=0000:0040 ;;
      esac
    done
    if wait_card; then ok "the card is back after: $what"; return 0; fi
  done
  for p; do note "$p: $(link_state "$p")"; done
  return 1
}

stale_shells() {  # the Alveo U250's stock XRT shell functions (10ee:5004 the management, 10ee:5005
  # the user function). A JTAG load replaces the configuration behind the same devfns; the
  # shell's functions are still enumerated until they are removed, and the rescan then builds
  # the image's own (10ee:7028) at them. Only the pairs on a port the last rescan recorded as a
  # card's, or -- when there is no record -- a unique pair, so a second card of the machine that
  # XRT still drives is never touched.
  local d b p out="" n=0
  for d in "$pci"/devices/*; do
    [[ "$(cat "$d/vendor" 2>/dev/null)" == 0x10ee ]] || continue
    case "$(cat "$d/device" 2>/dev/null)" in 0x5004|0x5005) ;; *) continue ;; esac
    b="$(basename "$d")"; p="$(port_of "$b")"
    if [[ -s $state && -n $p ]]; then
      grep -qw "$p" "$state" 2>/dev/null || continue
    fi
    out+=" $b"; n=$((n + 1))
  done
  if ((n > 0 && n <= 2)); then echo $out; fi      # (two functions: a unique pair)
}

fix_bridge_window() {  # the root port's memory-behind-bridge window (0x20/0x22): this host's
  # firmware leaves it disabled (0x20 = 0x0000fff0) while it assigns the card's non-prefetchable
  # BARs above it, and every MMIO access is then a UR (0xffffffff, DevSta UnsupReq) although the
  # config cycles work. Widen the window to cover the card's non-prefetchable BARs.
  local b p s e fl lo hi cb cl
  command -v setpci >/dev/null || return 0
  for b in $(cards); do
    p="$(port_of "$b")"
    [[ -n $p ]] || continue
    [[ -f "$pci/devices/$b/resource" ]] || continue
    lo=""; hi=""
    while read -r s e fl; do                # "0xSTART 0xEND 0xFLAGS": bash reads 0x.. itself
      (( (fl & 0x200) && !(fl & 0x2000) )) || continue  # memory, not prefetchable
      (( s != 0 && s < 0x100000000 )) || continue
      if [[ -z $lo ]] || (( s < lo )); then lo=$s; fi
      if [[ -z $hi ]] || (( e > hi )); then hi=$e; fi
    done < "$pci/devices/$b/resource"
    [[ -n $lo && -n $hi ]] || continue
    lo=$(( lo & ~0xFFFFF )); hi=$(( hi | 0xFFFFF ))
    cb=$(( 0x$(setpci -s "$p" 20.w 2>/dev/null || echo 0000) << 16 ))
    cl=$(( (0x$(setpci -s "$p" 22.w 2>/dev/null || echo 0000) << 16) | 0xFFFFF ))
    if (( lo >= cb && hi <= cl )); then continue; fi
    setpci -s "$p" 20.w=$(printf '%04x' $(( lo >> 16 ))) 22.w=$(printf '%04x' $(( hi >> 16 ))) \
      && ok "$p: memory window $(printf '0x%08x-0x%08x' $lo $hi) (BARs of $b; was disabled)" \
      || note "$p: could not enable the memory window for $b's BARs"
  done
}

rescan_cards() {  # remove the cards (and a stock shell's functions) and rescan; when none is
  # back, relink. 0: a card is on the bus
  local ports b s drv
  ports="$(card_ports)"
  if [[ -n $ports ]]; then echo "$ports" > "$state"; fi
  hold_ports $ports
  for b in $(cards) $(stale_shells); do
    drv="$(basename "$(readlink "$pci/devices/$b/driver" 2>/dev/null)")"
    if [[ -n $drv && $drv != . ]]; then
      note "$b: unbinding from $drv"
      echo "$b" > "$pci/drivers/$drv/unbind" 2>/dev/null || true
    fi
    note "removing $b"; remove_dev "$b"
  done
  rescan_bus
  if [[ -z "$(cards)" ]]; then note "no card after the rescan"; relink $ports || true; fi
  release_ports
  fix_bridge_window
  [[ -n "$(cards)" ]]
}
