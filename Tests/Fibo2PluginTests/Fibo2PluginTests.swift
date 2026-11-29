import Fibo2
import Foundation
@testable import Fibo2Plugin
@testable import GaeaPluginKit
import GaeaProtocol
import MLXFibo2
import MLXToolKit
import Testing

@Suite struct Fibo2PluginTests {
    static let fox = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .appending(path: "Fixtures/fox.png")

    func job(_ operation: String, _ params: [String: JSONValue] = [:], model: [String: JSONValue] = [:],
             text: (String, String)? = ("prompt", "a red fox in the snow"), images: [URL] = [], mask: URL? = nil,
             seed: UInt64? = 7) throws -> Job {
        var inputs: [String: [URL]] = [:]
        if let (name, value) = text {
            let url = FileManager.default.temporaryDirectory.appending(path: "fibo2-test-\(UUID().uuidString).txt")
            try Data(value.utf8).write(to: url)
            inputs[name] = [url]
        }
        if !images.isEmpty { inputs["images"] = images }
        if let mask { inputs["mask"] = [mask] }
        return Job(requestID: "r", job: "job_1", operation: operation, model: modelID, lane: "bf16", inputs: inputs,
                   params: params, modelParams: model, adapters: [], seed: seed, outputDir: URL(fileURLWithPath: "/tmp"))
    }

    @Test func sizesAreFittedToTheTrainedArea() throws {
        #expect(try plan((1024, 1024)).warning == nil)
        #expect(try plan((1424, 800)).warning == nil)
        let big = try plan((2048, 2048))
        #expect(big.width == 1072 && big.height == 1072 && big.warning?.code == "size_snapped")
        #expect(big.width * big.height <= maxPixels)
        let odd = try plan((1000, 700))
        #expect(odd.width == 992 && odd.height == 688)
        #expect(throws: GPPError.self) { try plan((128, 128)) }
        // Every fitted size is inside the package's envelope: the package refuses, so the worker fits first.
        for size in [(4000, 3000), (1920, 1080), (500, 2000), (1024, 1024)] {
            let fitted = try plan(size)
            #expect(Fibo2Envelope.violation(width: fitted.width, height: fitted.height, imageCount: 0) == nil)
        }
    }

    @Test func sharedSettingsHaveTheCardsDefaultsAndTheirRanges() throws {
        let plain = try Shared(job("image.generate"))
        #expect(plain.steps == 50 && plain.guidance == 5 && plain.count == 1 && plain.seed == 7 && plain.negative == nil)
        let set = try Shared(job("image.generate", ["count": 3, "negative_prompt": "blurry"],
                                 model: ["x-fibo2.steps": 30, "x-fibo2.guidance": 3.5, "x-fibo2.text_images": false]))
        #expect(set.steps == 30 && set.guidance == 3.5 && set.count == 3 && set.negative == "blurry" && !set.textImages)
        #expect(throws: GPPError.self) { try Shared(job("image.generate", model: ["x-fibo2.steps": 0])) }
        #expect(throws: GPPError.self) { try Shared(job("image.generate", model: ["x-fibo2.guidance": 0.5])) }
        #expect(throws: GPPError.self) { try Shared(job("image.generate", ["count": 5])) }
        // Without guidance there is no negative pass.
        let unguided = try Shared(job("image.generate", ["negative_prompt": "blurry"], model: ["x-fibo2.guidance": 1]))
        #expect(unguided.negative == nil && unguided.warnings.map(\.code) == ["negative_prompt_ignored"])
        // Gaea's normalizer rewrites the prompt and reports it; the worker says nothing about prompt_enhance (AB-A-0304).
        #expect(try Shared(job("image.generate", ["prompt_enhance": "on"])).warnings.isEmpty)
        #expect(try Shared(job("image.generate", seed: nil)).seed < (1 << 31))
    }

    @Test func theRequestsCarryWhatTheJobAsked() throws {
        let request = Fibo2Request(prompt: "a fox", negative: nil, width: 1024, height: 1024, steps: 30, guidance: 4, seed: 9,
                                   textImages: false)
        let t2i = request.generate(index: 2)
        #expect(t2i.prompt == "a fox" && t2i.negativePrompt == nil && t2i.steps == 30 && t2i.guidanceScale == 4 && t2i.seed == 11)
        #expect(t2i.metaData[Fibo2MetaKeys.textImages] == .bool(false))
        let edit = Fibo2Request(prompt: "make it snow", width: nil, height: nil, seed: 9).edit([Image(format: .png, data: Data())])
        #expect(edit.width == nil && edit.height == nil && edit.images.count == 1 && edit.metaData.isEmpty)
    }

    @Test func anEditWithoutASizeReportsTheTrainedSize() throws {
        let input = try #require(orientedPixelSize(of: Self.fox))
        let trained = Fibo2ImagePrep.imageSize(aspectRatio: Double(input.0) / Double(input.1))
        #expect(trained.width % 16 == 0 && trained.height % 16 == 0)
        #expect(Fibo2Envelope.violation(width: trained.width, height: trained.height, imageCount: 1) == nil)
    }

    /// A grey picture with a white square in it, as a mask for a `width` × `height` picture.
    func maskFile(width: Int, height: Int) throws -> URL {
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        for y in (height / 4)..<(height / 2) {
            for x in (width / 4)..<(width / 2) { for c in 0..<3 { rgb[(y * width + x) * 3 + c] = 255 } }
        }
        let url = FileManager.default.temporaryDirectory.appending(path: "fibo2-mask-\(UUID().uuidString).png")
        try Fibo2RGBImage(rgb: rgb, width: width, height: height).pngData().write(to: url)
        return url
    }

    /// Gaea's image.fill and image.extend for a `masked_edit` offer: an image.edit with a `mask` input (AB-A-0353).
    @Test func aMaskedEditStretchesThePictureAndItsMaskToTheSizeAsked() throws {
        let input = try #require(orientedPixelSize(of: Self.fox))
        let mask = try maskFile(width: input.0, height: input.1)
        // The size Gaea asks: the picture's, fitted to the offer's limits. Here a size off the picture's ratio by the grid.
        let asked = try plan((input.0 * 2 - 20, input.1 * 2))
        let call = try #require(try edit(.editTurbo).calls(job("image.edit", ["size": ["width": .int(Int64(asked.width)),
                                                                                    "height": .int(Int64(asked.height))]],
                                                               text: ("instruction", "a red mug"), images: [Self.fox], mask: mask)).first)
        let request = try #require(call.request as? IEditRequest)
        #expect(request.width == asked.width && request.height == asked.height && request.prompt == "a red mug")
        #expect(call.effective["size"] == ["width": .int(Int64(asked.width)), "height": .int(Int64(asked.height))])
        // The whole frame, at the output size: the package's cover-and-crop has nothing left to cut.
        let picture = try Fibo2RGBImage.read(data: try #require(request.images.first).data)
        #expect(request.images.count == 1 && picture.width == asked.width && picture.height == asked.height)
        guard case .string(let encoded)? = request.metaData[Fibo2MetaKeys.mask] else {
            Issue.record("no mask in metaData"); return
        }
        let hole = try Fibo2RGBImage.read(data: try #require(Data(base64Encoded: encoded)))
        #expect(hole.width == asked.width && hole.height == asked.height)
        // The square is still where it was, in proportion: white at its centre, black at the frame's.
        func value(_ fx: Double, _ fy: Double) -> UInt8 { hole.rgb[(Int(fy * Double(hole.height)) * hole.width + Int(fx * Double(hole.width))) * 3] }
        #expect(value(0.375, 0.375) > 250 && value(0.75, 0.75) < 5)
        let prepared = Fibo2ImagePrep.prepare(images: [picture], mask: Fibo2ImagePrep.luma(hole), width: asked.width, height: asked.height)
        #expect(prepared.width == asked.width && prepared.height == asked.height)
        let centre = (Int(0.375 * Double(asked.height)) * asked.width + Int(0.375 * Double(asked.width))) * 3
        #expect(Array(prepared.crops[0].rgb[centre..<(centre + 3)]) == [128, 128, 128])
    }

    @Test func aMaskedEditWithoutASizeKeepsThePicturesOwn() throws {
        let input = try #require(orientedPixelSize(of: Self.fox))
        let own = try plan(input)
        let call = try #require(try edit(.dev).calls(job("image.edit", text: ("instruction", "a red mug"), images: [Self.fox],
                                                         mask: try maskFile(width: input.0, height: input.1))).first)
        let request = try #require(call.request as? IEditRequest)
        #expect(request.width == own.width && request.height == own.height)
        // Not the trained size for its aspect ratio, which an edit without a mask reports.
        #expect(abs(Double(own.width) / Double(own.height) - Double(input.0) / Double(input.1)) < 0.02 * Double(input.0) / Double(input.1))
    }

    /// A picture under the model's smallest size is drawn larger at its own aspect ratio, not refused.
    @Test func aMaskedEditOfASmallPictureIsDrawnLarger() throws {
        #expect(MaskedEdit.atLeastTheMinimum((300, 200)) == (336, 224))
        #expect(MaskedEdit.atLeastTheMinimum((200, 200)) == (256, 256))
        #expect(MaskedEdit.atLeastTheMinimum((1000, 48)).0 * MaskedEdit.atLeastTheMinimum((1000, 48)).1 >= minPixels)
        #expect(MaskedEdit.atLeastTheMinimum((496, 288)) == (496, 288) && MaskedEdit.atLeastTheMinimum((4000, 3000)) == (4000, 3000))
        for small in [(300, 200), (200, 200), (120, 400), (1000, 48)] {
            let fitted = try plan(MaskedEdit.atLeastTheMinimum(small))
            #expect(Fibo2Envelope.violation(width: fitted.width, height: fitted.height, imageCount: 1) == nil)
        }
    }

    @Test func aMaskedEditRefusesWhatItCantRun() throws {
        let input = try #require(orientedPixelSize(of: Self.fox))
        let mask = try maskFile(width: input.0, height: input.1)
        // Two pictures, a mask of another size, a mask that isn't a picture.
        #expect(throws: GPPError.self) {
            try edit(.editTurbo).calls(job("image.edit", text: ("instruction", "x"), images: [Self.fox, Self.fox], mask: mask))
        }
        #expect(throws: GPPError.self) {
            try edit(.editTurbo).calls(job("image.edit", text: ("instruction", "x"), images: [Self.fox],
                                           mask: try maskFile(width: input.0 / 2, height: input.1 / 2)))
        }
        let junk = FileManager.default.temporaryDirectory.appending(path: "fibo2-junk-\(UUID().uuidString).png")
        try Data("not a picture".utf8).write(to: junk)
        #expect(throws: GPPError.self) {
            try edit(.editTurbo).calls(job("image.edit", text: ("instruction", "x"), images: [Self.fox], mask: junk))
        }
    }

    /// An image.edit with no mask is the edit it was: the picture's own bytes, no size, no mask key.
    @Test func anEditWithoutAMaskIsUnchanged() throws {
        let call = try #require(try edit(.editTurbo).calls(job("image.edit", text: ("instruction", "make it night"),
                                                               images: [Self.fox])).first)
        let request = try #require(call.request as? IEditRequest)
        #expect(request.width == nil && request.height == nil && request.metaData.isEmpty)
        #expect(request.images.map(\.data) == [try Data(contentsOf: Self.fox)])
        let input = try #require(orientedPixelSize(of: Self.fox))
        let trained = Fibo2ImagePrep.imageSize(aspectRatio: Double(input.0) / Double(input.1))
        #expect(call.effective["size"] == ["width": .int(Int64(trained.width)), "height": .int(Int64(trained.height))])
    }

    /// The package wraps a typed instruction in the same JSON the `edit_instruction` form gives: the model reads one text.
    @Test func aTypedInstructionAndItsJSONFormReachTheModelAsTheSameText() {
        let typed = Fibo2Prompt.shape("Place a red mug in the masked area.", imageCount: 1)
        let json = Fibo2Prompt.shape(#"{"edit_instruction":"Place a red mug in the masked area."}"#, imageCount: 1)
        #expect(typed == json)
    }

    @Test func editTurboHasNoGuidanceAndItsOwnSteps() throws {
        let turbo = try Shared(job("image.edit", ["negative_prompt": "blurry"], model: ["x-fibo2.guidance": 7]),
                               model: .editTurbo, counted: false)
        #expect(turbo.steps == 4 && turbo.guidance == 1 && turbo.negative == nil)
        #expect(turbo.warnings.map(\.code) == ["negative_prompt_ignored"])
        #expect(turbo.effective(width: 1024, height: 1024, model: .editTurbo, counted: false)["x-fibo2.guidance"] == nil)
        #expect(throws: GPPError.self) { try Shared(job("image.edit", model: ["x-fibo2.steps": 17]), model: .editTurbo) }
        #expect(try Shared(job("image.edit", model: ["x-fibo2.steps": 8]), model: .editTurbo).steps == 8)
        #expect(configuration(.editTurbo, quant: .int8).variant == .editTurbo)
        #expect(configuration(.editTurbo, quant: .int8).defaultSteps == 4)
        #expect(params(.editTurbo)["properties"]?["x-fibo2.guidance"] == nil)
        #expect(params(.dev)["properties"]?["x-fibo2.guidance"] != nil)
    }

    @Test func aMatteCarriesItsKindAndASeedOnlyWhenAsked() throws {
        let image = Image(format: .png, data: Data([1]))
        let plain = MatteCall().request(image)
        #expect(plain.preferredKind == .softAlpha && plain.metaData.isEmpty)
        #expect(MatteCall().effective == ["x-fibo2.kind": "softAlpha", "seed": 0, "x-fibo2.seed": 0])
        let asked = MatteCall(kind: .binary, seed: 9)
        #expect(asked.request(image).preferredKind == .binary)
        #expect(asked.request(image).metaData[Fibo2MetaKeys.seed] == .int(9))
        #expect(asked.effective == ["x-fibo2.kind": "binary", "seed": 9, "x-fibo2.seed": 9])
        #expect(configuration(.rmbg, quant: .int8).variant == .rmbg)
        #expect(Model.rmbg.id == "rmbg-3" && !Model.rmbg.generates)
    }

    /// MES image.matte has no `seed`, so through Gaea the redraw seed is the extension `x-fibo2.seed` (AB-A-0328).
    @Test func aMatteSeedTravelsAsAnExtension() throws {
        func matteJob(model: [String: JSONValue] = [:], seed: UInt64? = nil) throws -> Job {
            try job("image.matte", model: model, text: nil, seed: seed)
        }
        #expect(try matteSeed(matteJob()) == 0)
        #expect(try matteSeed(matteJob(model: ["x-fibo2.seed": 7])) == 7)
        // A GPP host that sends the job's own seed is still honoured; the extension wins when both are sent.
        #expect(try matteSeed(matteJob(seed: 5)) == 5)
        #expect(try matteSeed(matteJob(model: ["x-fibo2.seed": 7], seed: 5)) == 7)
        #expect(try matteSeed(matteJob(model: ["x-fibo2.seed": .int(Int64(Int32.max))])) == maxMatteSeed)
        for bad: JSONValue in [-1, .int(Int64(Int32.max) + 1), 1.5, "7", true] {
            #expect(throws: GPPError.self) { try matteSeed(matteJob(model: ["x-fibo2.seed": bad])) }
        }
        #expect(throws: GPPError.self) { try matteSeed(matteJob(seed: UInt64(Int32.max) + 1)) }
    }

    @Test func theManifestOffersThreeNamedOnlyNonCommercialModels() throws {
        let manifest = try fibo2Plugin.manifest()
        // An older Gaea ignores `masked_edit` and keeps the models off fill and extend, so the floor stays.
        #expect(manifest.version == "0.4.0" && manifest.minGaea == "1.9.0")
        #expect(manifest.models.map(\.id) == ["fibo-2-dev", "fibo-2-edit-turbo", "rmbg-3"])
        for model in manifest.models {
            #expect(model.lanes.map(\.id) == ["bf16", "int8", "int4"] && model.lanes[0].default)
        }
        // Bria's own gated repos, pinned to commits; nothing is mirrored.
        for lane in manifest.models[0].lanes {
            #expect(lane.resolved.weightSources.map(\.repo) == ["briaai/Fibo-2.0-dev"])
            #expect(lane.resolved.weightSources[0].revision?.count == 40)
        }
        for lane in manifest.models[1].lanes {
            #expect(lane.resolved.weightSources.map(\.role) == ["transformer", "shared"])
            #expect(lane.resolved.weightSources.allSatisfy { $0.repo == "briaai/Fibo-2.0-edit-turbo" && $0.revision?.count == 40 })
        }
        // RMBG 3.0: its own transformer, on Edit Turbo's text encoder and VAE.
        for lane in manifest.models[2].lanes {
            #expect(lane.resolved.weightSources.map(\.repo) == ["briaai/RMBG-3.0", "briaai/Fibo-2.0-edit-turbo"])
            #expect(lane.resolved.weightSources.allSatisfy { $0.revision?.count == 40 })
        }
        #expect(manifest.offers.map(\.operation) == ["image.generate", "image.edit", "image.edit", "image.matte"])
        #expect(manifest.offers.map { $0.modelID } == ["fibo-2-dev", "fibo-2-dev", "fibo-2-edit-turbo", "rmbg-3"])
        for offer in manifest.offers {
            let model = offer.model
            #expect(model["license"]?["spdx"] == "CC-BY-NC-4.0" && model["license"]?["commercial_use"] == false)
            #expect(model["license"]?["accepted_required"] == true && model["named_only"] == true)
            // The licence binds each user, and asks for attribution (AB-A-0297).
            #expect(model["license"]?["user_accept_required"] == true)
            #expect(model["license"]?["attribution"]?.stringValue == (offer.modelID == "rmbg-3"
                ? "Background removed with RMBG 3.0 by Bria AI (CC BY-NC 4.0)" : "Made with Fibo 2.0 by Bria AI (CC BY-NC 4.0)"))
            #expect(model["speed_class"] != nil && model["memory_class"] == "large")
            #expect(model["license"]?["notice"]?.stringValue?.contains("non-commercial") == true)
        }
        #expect(manifest.offers[1].limits?.maxImages == 5 && manifest.offers[2].limits?.maxImages == 5)
        #expect(manifest.offers[0].model["speed_class"] == "slow" && manifest.offers[2].model["speed_class"] == "standard")
        // The edit crops to a trained aspect ratio, so Gaea keeps both models off the marker route; fill and extend
        // go through the models' own mask on Gaea 1.11.0 (GPP-1 §4.3, AB-A-0353).
        #expect(manifest.offers[0].supports == nil)
        for offer in manifest.offers[1...2] {
            #expect(offer.supports == ["image_to_image": true, "masked_edit": true])
        }
        // The matte takes a picture of any size and one option.
        let matte = manifest.offers[3]
        #expect(matte.supports == nil && matte.limits?.maxImages == 1 && matte.limits?.maxPixels == 8192 * 8192)
        #expect(matte.params?["properties"]?["x-fibo2.kind"]?["default"] == "softAlpha")
        let seed = matte.params?["properties"]?["x-fibo2.seed"]
        #expect(seed?["type"] == "integer" && seed?["default"] == 0 && seed?["minimum"] == 0)
        #expect(seed?["maximum"] == .int(Int64(Int32.max)) && seed?["x-mes-ui"]?["widget"] == "seed")
        #expect(matte.model["license"]?["notice"]?.stringValue?.contains("briaai/RMBG-3.0") == true)
        #expect(manifest.engine?.contract == MLXEngineRelease.contract)
    }
}
