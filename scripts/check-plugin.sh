#!/bin/zsh
# Drives the signed bundle over GPP the way Gaea does, with every .build folder hidden, so MLX can
# only find its metallib inside the bundle:
#
#   1. gaea-plugin-check (GaeaPluginKit's tiny host): static signature check against the team's
#      Developer ID requirement, launch with Process.launchRequirement, hello against the manifest,
#      configure → prepare Fibo 2.0 Dev int8 → image.generate (a 512² image, seed 42, 8 steps) → memory.query →
#      shutdown, against the weights already in the models root (CHECK_MODELS_ROOT); then, when that root also holds
#      briaai/RMBG-3.0, an image.matte of the fox fixture with rmbg-3 and x-fibo2.seed 7, sent as a model param the
#      way Gaea sends a request's extensions, and reported back in effective; and, when it holds
#      briaai/Fibo-2.0-edit-turbo, a masked image.edit of the fox with fibo-2-edit-turbo: the picture and a `mask`
#      input as Gaea 1.11.0 sends a fill, at 320×256, which the worker must return whole (stretched, not cropped);
#   2. tools/validate.py --transcript on the session it wrote;
#   3. a control: the same worker binary outside its bundle must NOT find a metallib.
#
#   scripts/check-plugin.sh            (after scripts/build-plugin.sh)
#
# On a machine with no Metal device (some CI runners) only the signature, the launch and hello are
# checked, and the script says so; the GPU half must then be run on a Mac (CHECK_GPU=required forces it).
set -euo pipefail
ROOT=${0:A:h:h}
cd $ROOT
NAME=${PLUGIN_BUNDLE_NAME:-fibo2}
SPEC=${GAEA_SPEC_ROOT:-$ROOT/../gaea-mes-media-server}
B=$ROOT/dist/$NAME.gaeaplugin
PARAMS=${CHECK_PARAMS:-'{"size":{"width":512,"height":512},"count":1,"x-fibo2.steps":8}'}
# The weights: no download in a check (Bria's repo is gated). CHECK_MODELS_ROOT must already hold briaai/Fibo-2.0-dev
# at the pinned commit, in the Hugging Face cache layout; the int8 lane quantizes it on load.
MODELS=${CHECK_MODELS_ROOT:-$HOME/Library/Application Support/MLXEngine/Models}
step() { print -P "%B==> $*%b" }

step "build gaea-plugin-check"
xcrun swift build -c release --product gaea-plugin-check
TOOLS=$(mktemp -d)
cp "$(xcrun swift build -c release --show-bin-path)/gaea-plugin-check" $TOOLS/
EXE=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["executable"])' $B/Contents/Resources/manifest.json)
# The control's copy: outside the bundle its Developer ID seal no longer holds (the kernel kills it
# at exec), so it is re-signed ad hoc. What's left to differ is only where the metallib can come from.
mkdir -p $TOOLS/bare && cp $B/Contents/MacOS/$EXE $TOOLS/bare/ && codesign -f -s - $TOOLS/bare/$EXE

# Hide every build folder the worker could fall back to. Restored on exit, whatever happens.
hidden=()
for dir in $ROOT/.build ${GAEA_PLUGIN_KIT_PATH:+${GAEA_PLUGIN_KIT_PATH:A}/.build}; do
  [[ -d $dir ]] || continue
  mv $dir $dir.hidden-$$ && hidden+=($dir)
done
restore() { for dir in $hidden; do [[ -d $dir.hidden-$$ ]] && mv $dir.hidden-$$ $dir; done }
trap restore EXIT INT TERM
step "hidden: ${hidden:-none}"

gpu=yes
system_profiler SPDisplaysDataType 2>/dev/null | grep -q "Metal Support" || gpu=no
if [[ $gpu == no ]]; then
  [[ ${CHECK_GPU:-auto} == required ]] && { print -u2 "no Metal device, and CHECK_GPU=required"; exit 1 }
  step "no Metal device here: checking signature, launch and hello only (run scripts/check-plugin.sh on a Mac for the GPU half)"
  $TOOLS/gaea-plugin-check $B --no-run --models-root "$MODELS" --session $ROOT/dist/check-session.gpp | tee $ROOT/dist/check.log
  python3 $SPEC/tools/validate.py --transcript $ROOT/dist/check-session.gpp
  step "check passed WITHOUT the GPU job"
  exit 0
fi

step "drive $NAME.gaeaplugin over GPP"
$TOOLS/gaea-plugin-check $B --operation image.generate --model fibo-2-dev --lane int8 --params $PARAMS --seed 42 \
  --text "prompt=A photorealistic lighthouse on a rocky coast at dusk, warm light in the lantern room, waves breaking on dark rocks in the foreground, a clear violet sky" \
  --models-root "$MODELS" --budget ${CHECK_BUDGET:-64000000000} --timeout 600 --session $ROOT/dist/check-session.gpp | tee $ROOT/dist/check.log
grep -q '"media_type":"image/png"' $ROOT/dist/check.log || { print -u2 "the job returned no PNG"; exit 1 }

step "validate the session (tools/validate.py --transcript)"
python3 $SPEC/tools/validate.py --transcript $ROOT/dist/check-session.gpp

# RMBG 3.0, when the models root holds it (its transformer, beside Dev's text encoder and VAE): one image.matte of the
# fox fixture on the int8 lane, with a seed other than the default. The mask is the picture's size, a grey PNG.
if [[ -d "$MODELS/models--briaai--RMBG-3.0" ]]; then
  step "drive image.matte (rmbg-3) over GPP"
  $TOOLS/gaea-plugin-check $B --operation image.matte --model rmbg-3 --lane int8 --input image=$ROOT/Tests/Fixtures/fox.png \
    --model-params '{"x-fibo2.seed":7}' \
    --models-root "$MODELS" --budget ${CHECK_BUDGET:-64000000000} --timeout 600 --session $ROOT/dist/check-matte-session.gpp | tee $ROOT/dist/check-matte.log
  grep -q '"media_type":"image/png"' $ROOT/dist/check-matte.log || { print -u2 "image.matte returned no PNG"; exit 1 }
  grep -q '"x-fibo2.seed":7' $ROOT/dist/check-matte.log && grep -q '[{,]"seed":7' $ROOT/dist/check-matte.log \
    || { print -u2 "image.matte didn't run with x-fibo2.seed 7"; exit 1 }
  python3 $SPEC/tools/validate.py --transcript $ROOT/dist/check-matte-session.gpp
else
  step "no briaai/RMBG-3.0 under $MODELS: image.matte not driven"
fi

# A masked edit, when the models root holds Edit Turbo: what Gaea 1.11.0 sends for an image.fill naming the model
# (GPP-1 §4.3 `masked_edit`). 320×256 is not the fox's square, so a worker that cropped would say so in its size.
if [[ -d "$MODELS/models--briaai--Fibo-2.0-edit-turbo" ]]; then
  step "drive a masked image.edit (fibo-2-edit-turbo) over GPP"
  $TOOLS/gaea-plugin-check $B --operation image.edit --model fibo-2-edit-turbo --lane int8 \
    --input images=$ROOT/Tests/Fixtures/fox.png --input mask=$ROOT/Tests/Fixtures/fox-mask.png \
    --text "instruction=a small red bird" --params '{"size":{"width":320,"height":256}}' --seed 42 \
    --models-root "$MODELS" --budget ${CHECK_BUDGET:-64000000000} --timeout 600 --session $ROOT/dist/check-masked-session.gpp | tee $ROOT/dist/check-masked.log
  grep -q '"media_type":"image/png"' $ROOT/dist/check-masked.log || { print -u2 "the masked image.edit returned no PNG"; exit 1 }
  grep -q '"size":{"height":256,"width":320}' $ROOT/dist/check-masked.log \
    || { print -u2 "the masked image.edit didn't run at the size asked (320×256)"; exit 1 }
  python3 $SPEC/tools/validate.py --transcript $ROOT/dist/check-masked-session.gpp
else
  step "no briaai/Fibo-2.0-edit-turbo under $MODELS: the masked image.edit not driven"
fi

step "control: the bare worker, outside its bundle, must not find a metallib"
cache=$TOOLS/cache; mkdir -p $cache
# Preparing the model is its first GPU work; without the bundle's metallib it must fail there.
( print '{"type":"configure","id":"h1","budget":{"ceilingBytes":64000000000,"wiresWeights":false},"models_root":"'$MODELS'","cache_root":"'$cache'","settings":{}}'
  print '{"type":"prepare","id":"h2","model":"fibo-2-dev","lane":"int8"}'
  sleep 60 ) | (cd $TOOLS/bare && ./$EXE > $TOOLS/control.out 2> $TOOLS/control.err) || true
grep -q '"type":"hello"' $TOOLS/control.out || { print -u2 "control: the bare worker never started"; exit 1 }
if grep -q '"type":"prepared"' $TOOLS/control.out; then
  print -u2 "control FAILED: the bare worker ran a kernel, so a metallib outside the bundle is reachable"; exit 1
fi
grep -q 'Failed to load the default metallib' $TOOLS/control.err || { print -u2 "control: failed for another reason:"; cat $TOOLS/control.err >&2; exit 1 }
print "control: the bare worker said hello, then: $(grep -o 'Failed to load the default metallib' $TOOLS/control.err | head -1)"
step "check passed"
