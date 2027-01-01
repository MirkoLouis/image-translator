# Shared by the build scripts: download a file and keep it only if its hash matches.

# Usage: download URL SHA256 FILE
download() {
    if ! echo "$2  $3" | sha256sum --check --status &>/dev/null; then
        curl --fail --silent --show-error --location --retry 3 --output "$3.part" "$1"
        echo "$2  $3.part" | sha256sum --check --quiet
        mv "$3.part" "$3"
    fi
}
