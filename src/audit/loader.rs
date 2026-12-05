//! Static x86-64 image loading and function discovery.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use gimli::{BaseAddresses, CieOrFde, EhFrame, LittleEndian, UnwindSection};
use iced_x86::{Code, Decoder, DecoderOptions, Mnemonic};
use object::read::pe::{ExportTarget, PeFile64};
use object::{
    Architecture, File, FileKind, Object, ObjectSection, ObjectSegment, ObjectSymbol,
    ObjectSymbolTable, RelocationFlags, RelocationTarget, SectionFlags, SectionKind, SymbolKind,
};

use super::model::{BinaryFormat, CallAbi, FunctionSpan, LoadedImage, TextSection};

type Range = (u64, u64);

/// Read a supported binary or a JIT disassembly without executing it.
pub(super) fn load_image(path: &Path, require_jit_footer: bool) -> Result<LoadedImage, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    load_bytes(&bytes, require_jit_footer).map_err(|e| format!("{}: {e}", path.display()))
}

fn load_bytes(bytes: &[u8], require_jit_footer: bool) -> Result<LoadedImage, String> {
    let (format, abi) = match FileKind::parse(bytes) {
        Ok(FileKind::Pe64) => (BinaryFormat::Pe64, CallAbi::Win64),
        Ok(FileKind::Elf64) => (BinaryFormat::Elf, CallAbi::SysV),
        Ok(FileKind::Coff | FileKind::CoffBig) => (BinaryFormat::Coff, CallAbi::Win64),
        Ok(kind) => {
            return Err(format!(
                "Unsupported binary format: {kind:?}; expected x86-64"
            ));
        }
        Err(_) => {
            if bytes.starts_with(b"MZ")
                || bytes.starts_with(b"\x7fELF")
                || bytes.starts_with(&[0x64, 0x86])
            {
                return Err("Malformed x86-64 binary header".into());
            }
            return load_jit(bytes, require_jit_footer);
        }
    };
    let file = File::parse(bytes).map_err(|e| format!("Invalid binary: {e}"))?;
    if file.architecture() != Architecture::X86_64 || !file.is_little_endian() {
        return Err("Only little-endian x86-64 binaries are supported".into());
    }
    // object exposes PE section VAs using wrapping addition. Validate the
    // raw RVAs before consuming those addresses or looking up symbols.
    if format == BinaryFormat::Pe64 {
        let pe = PeFile64::parse(bytes).map_err(|e| e.to_string())?;
        let base = pe.relative_address_base();
        for section in pe.section_table().iter() {
            base.checked_add(u64::from(section.virtual_address.get(object::LittleEndian)))
                .and_then(|va| {
                    va.checked_add(u64::from(section.virtual_size.get(object::LittleEndian)))
                })
                .ok_or("PE section address overflow")?;
        }
        // object 0.36 computes COFF symbol addresses as base + section RVA
        // + raw symbol value without checked arithmetic. Both offsets are
        // 32-bit, even when the symbol lies outside its declared section.
        base.checked_add(2 * u64::from(u32::MAX))
            .ok_or("PE symbol address overflow")?;
    }
    let relocatable =
        format == BinaryFormat::Coff || file.kind() == object::ObjectKind::Relocatable;
    let mut image = LoadedImage {
        format,
        abi,
        image_base: file.relative_address_base(),
        ..Default::default()
    };
    if format == BinaryFormat::Elf {
        image.image_base = file.segments().map(|s| s.address()).min().unwrap_or(0);
    }
    // Relocatable sections commonly all have VA zero. Assign distinct synthetic
    // ranges for both text and data, retaining each section's original offset.
    let mut next_va = 0x1000;
    let mut text_map = BTreeMap::<usize, (usize, u64)>::new();
    let mut high = image.image_base;
    for section in file.sections() {
        let flags = section.flags();
        let executable = match flags {
            SectionFlags::Coff { characteristics } => {
                characteristics & object::pe::IMAGE_SCN_MEM_EXECUTE != 0
            }
            SectionFlags::Elf { sh_flags } => sh_flags & u64::from(object::elf::SHF_EXECINSTR) != 0,
            _ => section.kind() == SectionKind::Text,
        };
        let readonly = match flags {
            SectionFlags::Coff { characteristics } => {
                characteristics & object::pe::IMAGE_SCN_MEM_READ != 0
                    && characteristics & object::pe::IMAGE_SCN_MEM_WRITE == 0
            }
            SectionFlags::Elf { sh_flags } => {
                sh_flags & u64::from(object::elf::SHF_ALLOC) != 0
                    && sh_flags & u64::from(object::elf::SHF_WRITE) == 0
            }
            _ => matches!(
                section.kind(),
                SectionKind::ReadOnlyData | SectionKind::ReadOnlyString
            ),
        };
        if !executable && !readonly {
            continue;
        }
        let data = section
            .data()
            .map_err(|e| format!("Invalid section data: {e}"))?;
        // PE raw file alignment padding is not part of the virtual section.
        let data = if format == BinaryFormat::Pe64 {
            &data[..data
                .len()
                .min(usize::try_from(section.size()).unwrap_or(usize::MAX))]
        } else {
            data
        };
        if data.is_empty() {
            continue;
        }
        let start = if relocatable {
            next_va
        } else {
            section.address()
        };
        let end = start
            .checked_add(data.len() as u64)
            .ok_or("Section address overflow")?;
        high = high.max(end);
        if relocatable {
            next_va = end.checked_add(0xfff).ok_or("Synthetic address overflow")? & !0xfff;
        }
        if executable {
            text_map.insert(
                section.index().0,
                (image.text_sections.len(), section.address()),
            );
            image.text_sections.push(TextSection {
                name: section.name().unwrap_or("<unnamed>").into(),
                start_va: start,
                bytes: data.to_vec(),
            });
        } else {
            index_strings(start, data, &mut image.rdata_strings);
            image.rdata_bytes.insert(start, data.to_vec());
        }
    }
    if image.text_sections.is_empty() {
        return Err("Image has no file-backed executable sections".into());
    }
    let mut order: Vec<_> = image
        .text_sections
        .iter()
        .map(|s| (s.start_va, s.start_va + s.bytes.len() as u64))
        .collect();
    order.sort_unstable();
    if order.windows(2).any(|p| p[0].1 > p[1].0) {
        return Err("Overlapping executable sections".into());
    }
    for segment in file.segments() {
        let end = segment
            .address()
            .checked_add(segment.size())
            .ok_or("Segment address overflow")?;
        high = high.max(end);
    }
    image.image_size = high
        .checked_sub(image.image_base)
        .ok_or("Invalid image base")?;
    let mut ranges = Vec::new();
    let mut chained_parents = BTreeMap::new();
    let mut symbol_starts = BTreeSet::new();
    for symbol in file.symbols().chain(file.dynamic_symbols()) {
        if symbol.kind() != SymbolKind::Text || !symbol.is_definition() {
            continue;
        }
        let Some((index, original)) = symbol.section_index().and_then(|i| text_map.get(&i.0))
        else {
            continue;
        };
        let section = &image.text_sections[*index];
        let Some(offset) = symbol.address().checked_sub(*original) else {
            continue;
        };
        if offset >= section.bytes.len() as u64 {
            continue;
        }
        let start = section.start_va + offset;
        if let Ok(name) = symbol.name()
            && !name.is_empty()
        {
            image
                .native_symbols
                .entry(start)
                .or_insert_with(|| name.into());
        }
        symbol_starts.insert(start);
        if !relocatable && symbol.size() != 0 {
            let end = start
                .saturating_add(symbol.size())
                .min(section.start_va + section.bytes.len() as u64);
            ranges.push((start, end));
        }
    }
    if format == BinaryFormat::Pe64 {
        let pe = PeFile64::parse(bytes).map_err(|e| e.to_string())?;
        image.image_size = u64::from(
            pe.nt_headers()
                .optional_header
                .size_of_image
                .get(object::LittleEndian),
        );
        image
            .image_base
            .checked_add(image.image_size)
            .ok_or("PE image size overflow")?;
        for (range, parent) in pe_ranges(&pe)? {
            if !image
                .text_sections
                .iter()
                .any(|s| section_contains(s, range.0) && section_contains(s, range.1 - 1))
            {
                return Err("PE runtime function outside executable section".into());
            }
            ranges.push(range);
            chained_parents.insert(range.0, parent);
        }
        if let Some(exports) = pe.export_table().map_err(|e| e.to_string())? {
            for export in exports.exports().map_err(|e| e.to_string())? {
                let ExportTarget::Address(rva) = export.target else {
                    continue;
                };
                if rva == 0 {
                    continue; // Unassigned ordinal.
                }
                let address = image
                    .image_base
                    .checked_add(u64::from(rva))
                    .ok_or("PE export address overflow")?;
                let name = export.name.map_or_else(
                    || format!("#{}", export.ordinal),
                    |name| String::from_utf8_lossy(name).into_owned(),
                );
                image.native_symbols.entry(address).or_insert(name);
                if image
                    .text_sections
                    .iter()
                    .any(|s| section_contains(s, address))
                {
                    symbol_starts.insert(address);
                }
            }
        }
        pe_imports(&pe, &mut image)?;
    } else if format == BinaryFormat::Elf && !relocatable {
        ranges.extend(elf_ranges(&file)?);
        elf_plt(&file, &mut image)?;
    }
    if relocatable {
        // COFF symbol sizes are often zero. The next function symbol in that
        // section, or its end, defines the exact range.
        for section in &image.text_sections {
            let end = section.start_va + section.bytes.len() as u64;
            let mut starts = symbol_starts
                .range(section.start_va..end)
                .copied()
                .peekable();
            while let Some(start) = starts.next() {
                ranges.push((start, starts.peek().copied().unwrap_or(end)));
            }
        }
    }
    image.functions = discover_functions(
        &image.text_sections,
        &ranges,
        &symbol_starts,
        &image.native_symbols,
        !relocatable,
    );
    // Chained fragments can be disjoint; the model has contiguous byte
    // buffers, so associate each fragment with the parent's known name
    // without covering unrelated code or inventing a native symbol.
    for function in &mut image.functions {
        if function.raw_name.is_none()
            && let Some(parent) = chained_parents.get(&function.start_va)
        {
            function.raw_name = image.native_symbols.get(parent).cloned();
        }
    }
    Ok(image)
}

fn section_contains(s: &TextSection, address: u64) -> bool {
    address >= s.start_va && address - s.start_va < s.bytes.len() as u64
}

fn u32_at(data: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        data.get(offset..offset.checked_add(4)?)?.try_into().ok()?,
    ))
}

fn u64_at(data: &[u8], offset: usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        data.get(offset..offset.checked_add(8)?)?.try_into().ok()?,
    ))
}

fn runtime_function(data: &[u8]) -> Option<(u32, u32, u32)> {
    Some((u32_at(data, 0)?, u32_at(data, 4)?, u32_at(data, 8)?))
}

fn pe_ranges(pe: &PeFile64<'_>) -> Result<Vec<(Range, u64)>, String> {
    // object 0.36 exposes the exception directory through data_directory,
    // rather than the exception_data convenience method.
    let Some(directory) = pe.data_directory(object::pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION) else {
        return Ok(Vec::new());
    };
    let table = pe.section_table();
    let (directory_rva, directory_size) = directory.address_range();
    let data = directory
        .data(pe.data(), &table)
        .map_err(|e| e.to_string())?;
    let executable_range = |begin: u32, end: u32| {
        begin < end
            && table.iter().any(|section| {
                section.characteristics.get(object::LittleEndian)
                    & object::pe::IMAGE_SCN_MEM_EXECUTE
                    != 0
                    && section.contains_rva(begin)
                    && section.contains_rva(end - 1)
                    && section.pe_data_at(pe.data(), begin).is_some()
                    && section.pe_data_at(pe.data(), end - 1).is_some()
            })
    };
    if data.len() % 12 != 0 {
        return Err("Invalid PE runtime function directory length".into());
    }
    let mut groups = BTreeMap::<u32, Vec<(u32, u32)>>::new();
    for entry in data.as_chunks::<12>().0 {
        let (begin, end, unwind) = runtime_function(entry).ok_or("Invalid runtime function")?;
        if begin == 0 && end == 0 && unwind == 0 {
            continue;
        }
        if begin >= end {
            return Err("Invalid PE runtime function range".into());
        }
        let mut current = (begin, end, unwind);
        let mut visited = BTreeSet::new();
        let mut fragments = vec![(begin, end)];
        let mut parent = begin;
        let mut complete_chain = true;
        loop {
            // RUNTIME_FUNCTION_INDIRECT is a tagged RVA to another
            // RUNTIME_FUNCTION, not an UNWIND_INFO address. It can appear in
            // the chained record embedded in UNWIND_INFO (and in the table
            // itself), so resolve it before interpreting the target.
            let indirect = current.2 & 1 != 0;
            let target = if indirect { current.2 & !1 } else { current.2 };
            if !visited.insert((indirect, target)) || visited.len() > 256 {
                return Err("Cyclic PE chained unwind info".into());
            }

            if indirect {
                // RUNTIME_FUNCTION records are DWORD-aligned and 12 bytes
                // long. The indirect RVA must identify an exact entry in the
                // exception directory; do not reinterpret arbitrary bytes in
                // another section as a parent record.
                let Some(offset) = target.checked_sub(directory_rva) else {
                    complete_chain = false;
                    break;
                };
                let Some(end) = offset.checked_add(12) else {
                    complete_chain = false;
                    break;
                };
                if target & 3 != 0 || offset % 12 != 0 || end > directory_size {
                    complete_chain = false;
                    break;
                }
                let Some(parent_data) = data.get(offset as usize..) else {
                    complete_chain = false;
                    break;
                };
                let Some(indirect_parent) = runtime_function(parent_data) else {
                    complete_chain = false;
                    break;
                };
                if !executable_range(indirect_parent.0, indirect_parent.1) {
                    complete_chain = false;
                    break;
                }
                fragments.push((indirect_parent.0, indirect_parent.1));
                current = indirect_parent;
                parent = current.0;
                continue;
            }

            // UNWIND_INFO is DWORD-aligned. Only versions 1 and 2 have the
            // code-count semantics understood here. Unknown versions or
            // reserved flag combinations must not be mistaken for CHAININFO:
            // real binaries can contain opaque/rewritten records whose first
            // bytes happen to set the chain bit.
            if target & 3 != 0 {
                complete_chain = false;
                break;
            }
            let Some(info) = table.pe_data_at(pe.data(), target) else {
                complete_chain = false;
                break;
            };
            let Some(header) = info.get(..4) else {
                complete_chain = false;
                break;
            };
            let version = header[0] & 0x07;
            let flags = header[0] >> 3;
            if !matches!(version, 1 | 2) || flags > 4 {
                complete_chain = false;
                break;
            }
            if flags & 4 == 0 {
                break;
            }
            // Unwind codes are 2-byte slots, padded to an even slot count.
            let chain_offset = 4 + usize::from(header[2]).div_ceil(2) * 4;
            let Some(chained) = info.get(chain_offset..).and_then(runtime_function) else {
                complete_chain = false;
                break;
            };
            if !executable_range(chained.0, chained.1) {
                complete_chain = false;
                break;
            }
            current = chained;
            parent = current.0;
            fragments.push((current.0, current.1));
        }
        if !complete_chain {
            // Keep the authoritative outer .pdata function span, but do not
            // associate it with a partially decoded or fabricated parent.
            parent = begin;
            fragments.truncate(1);
        }
        groups.entry(parent).or_default().extend(fragments);
    }
    let base = pe.relative_address_base();
    let mut result = Vec::new();
    for (parent, mut fragments) in groups {
        fragments.sort_unstable();
        let mut merged: Vec<(u32, u32)> = Vec::new();
        for (start, end) in fragments {
            if let Some(last) = merged.last_mut()
                && start <= last.1
            {
                last.1 = last.1.max(end);
            } else {
                merged.push((start, end));
            }
        }
        let va = |rva: u32| {
            base.checked_add(u64::from(rva))
                .ok_or("PE function VA overflow")
        };
        for (start, end) in merged {
            result.push(((va(start)?, va(end)?), va(parent)?));
        }
    }
    Ok(result)
}

fn pe_imports(pe: &PeFile64<'_>, image: &mut LoadedImage) -> Result<(), String> {
    let Some(directory) = pe.data_directory(object::pe::IMAGE_DIRECTORY_ENTRY_IMPORT) else {
        return Ok(());
    };
    let table = pe.section_table();
    let (rva, size) = directory.address_range();
    let descriptors = table
        .pe_data_at(pe.data(), rva)
        .ok_or("Invalid PE import directory")?;
    // Windows accepts an unspecified import directory size; when supplied,
    // keep the descriptor walk within that extent.
    let descriptors = if size == 0 {
        descriptors
    } else {
        descriptors
            .get(..size as usize)
            .ok_or("Invalid PE import directory size")?
    };
    for desc in descriptors.as_chunks::<20>().0 {
        if desc.iter().all(|&b| b == 0) {
            return Ok(());
        }
        let ilt = u32_at(desc, 0).ok_or("Invalid import descriptor")?;
        let name_rva = u32_at(desc, 12).ok_or("Invalid import descriptor")?;
        let iat = u32_at(desc, 16).ok_or("Invalid import descriptor")?;
        let library = pe_string(
            table
                .pe_data_at(pe.data(), name_rva)
                .ok_or("Invalid import library RVA")?,
        )?;
        let lookup = if ilt == 0 { iat } else { ilt };
        let thunks = table
            .pe_data_at(pe.data(), lookup)
            .ok_or("Invalid import lookup RVA")?;
        let iat_data = table
            .pe_data_at(pe.data(), iat)
            .ok_or("Invalid import address RVA")?;
        let mut terminated = false;
        for (index, thunk) in thunks.as_chunks::<8>().0.iter().enumerate() {
            let value = u64_at(thunk, 0).ok_or("Invalid PE import thunk")?;
            if value == 0 {
                terminated = true;
                break;
            }
            if index >= iat_data.len() / 8 {
                return Err("PE import address table shorter than lookup table".into());
            }
            let name = if value >> 63 != 0 {
                format!("#{}", value as u16)
            } else {
                let name_rva = u32::try_from(value).map_err(|_| "Invalid import hint/name RVA")?;
                let data = table
                    .pe_data_at(pe.data(), name_rva)
                    .ok_or("Invalid import hint/name RVA")?;
                pe_string(data.get(2..).ok_or("Truncated import hint/name")?)?
            };
            let address = image
                .image_base
                .checked_add(u64::from(iat) + index as u64 * 8)
                .ok_or("Import VA overflow")?;
            image
                .iat_thunks
                .insert(address, format!("{library}!{name}"));
        }
        if !terminated {
            return Err("Unterminated PE import lookup table".into());
        }
    }
    Err("Unterminated PE import descriptor table".into())
}

fn pe_string(data: &[u8]) -> Result<String, String> {
    let end = data
        .iter()
        .position(|&b| b == 0)
        .ok_or("Unterminated PE string")?;
    Ok(String::from_utf8_lossy(&data[..end]).into_owned())
}

fn elf_ranges(file: &File<'_>) -> Result<Vec<Range>, String> {
    let Some(section) = file.section_by_name(".eh_frame") else {
        return Ok(Vec::new());
    };
    let data = section.data().map_err(|e| e.to_string())?;
    let mut frame = EhFrame::new(data, LittleEndian);
    frame.set_address_size(8);
    let mut bases = BaseAddresses::default().set_eh_frame(section.address());
    if let Some(text) = file.section_by_name(".text") {
        bases = bases.set_text(text.address());
    }
    if let Some(got) = file.section_by_name(".got") {
        bases = bases.set_got(got.address());
    }
    let mut entries = frame.entries(&bases);
    let mut ranges = Vec::new();
    while let Some(entry) = entries
        .next()
        .map_err(|e| format!("Invalid .eh_frame: {e}"))?
    {
        if let CieOrFde::Fde(partial) = entry {
            let fde = partial
                .parse(EhFrame::cie_from_offset)
                .map_err(|e| format!("Invalid .eh_frame FDE: {e}"))?;
            let start = fde.initial_address();
            let end = start
                .checked_add(fde.len())
                .ok_or("ELF function address overflow")?;
            if start < end {
                ranges.push((start, end));
            }
        }
    }
    Ok(ranges)
}

fn elf_plt(file: &File<'_>, image: &mut LoadedImage) -> Result<(), String> {
    let Some(symbols) = file.dynamic_symbol_table() else {
        return Ok(());
    };
    let Some(relocations) = file.dynamic_relocations() else {
        return Ok(());
    };
    let mut slots = BTreeMap::new();
    for (address, relocation) in relocations {
        if !matches!(
            relocation.flags(),
            RelocationFlags::Elf {
                r_type: object::elf::R_X86_64_JUMP_SLOT | object::elf::R_X86_64_GLOB_DAT
            }
        ) {
            continue;
        }
        let RelocationTarget::Symbol(index) = relocation.target() else {
            continue;
        };
        let symbol = symbols.symbol_by_index(index).map_err(|e| e.to_string())?;
        if let Ok(name) = symbol.name()
            && !name.is_empty()
        {
            slots.insert(address, name.to_owned());
        }
    }
    // Resolve the actual RIP-relative GOT slot encoded by each PLT jump.
    // This works with classic PLT, .plt.got and CET .plt.sec (endbr64).
    for section in &image.text_sections {
        if !matches!(
            section.name.as_str(),
            ".plt" | ".plt.got" | ".plt.sec" | ".iplt"
        ) {
            continue;
        }
        let mut decoder =
            Decoder::with_ip(64, &section.bytes, section.start_va, DecoderOptions::NONE);
        let mut previous_endbr = None;
        while decoder.can_decode() {
            let instruction = decoder.decode();
            if instruction.mnemonic() == Mnemonic::Jmp
                && instruction.is_ip_rel_memory_operand()
                && let Some(name) = slots.get(&instruction.ip_rel_memory_address())
            {
                let start = previous_endbr.unwrap_or(instruction.ip());
                image.iat_thunks.insert(start, name.clone());
                image
                    .iat_thunks
                    .insert(instruction.ip_rel_memory_address(), name.clone());
            }
            previous_endbr =
                (instruction.mnemonic() == Mnemonic::Endbr64).then_some(instruction.ip());
        }
    }
    Ok(())
}

fn discover_functions(
    sections: &[TextSection],
    ranges: &[Range],
    symbol_starts: &BTreeSet<u64>,
    names: &BTreeMap<u64, String>,
    scan_calls: bool,
) -> Vec<FunctionSpan> {
    let mut ranges = ranges.to_vec();
    ranges.sort_unstable();
    let covered: Vec<_> = sections
        .iter()
        .map(|section| {
            let end = section.start_va + section.bytes.len() as u64;
            let first = ranges.partition_point(|&(start, _)| start < section.start_va);
            let mut covered: Vec<Range> = Vec::new();
            for &(start, stop) in &ranges[first..] {
                if start >= end {
                    break;
                }
                if stop > end || start >= stop {
                    continue;
                }
                if let Some(last) = covered.last_mut()
                    && start < last.1
                {
                    // Aliases or intersecting authoritative ranges describe
                    // overlapping code; never count the same bytes twice.
                    last.1 = last.1.max(stop);
                } else {
                    covered.push((start, stop));
                }
            }
            covered
        })
        .collect();
    let mut calls = BTreeSet::new();
    if scan_calls {
        for (section, known) in sections.iter().zip(&covered) {
            let end = section.start_va + section.bytes.len() as u64;
            // Restart the decoder at known boundaries so preceding inline
            // data or an invalid instruction cannot hide a call in a function.
            let mut boundaries = BTreeSet::from([section.start_va, end]);
            for &(start, stop) in known {
                boundaries.extend([start, stop]);
            }
            boundaries.extend(symbol_starts.range(section.start_va..end).copied());
            let mut previous = section.start_va;
            for boundary in boundaries.into_iter().skip(1) {
                let bytes = &section.bytes[(previous - section.start_va) as usize
                    ..(boundary - section.start_va) as usize];
                let mut decoder = Decoder::with_ip(64, bytes, previous, DecoderOptions::NONE);
                while decoder.can_decode() {
                    let instruction = decoder.decode();
                    if instruction.code() == Code::Call_rel32_64 {
                        calls.insert(instruction.near_branch_target());
                    }
                }
                previous = boundary;
            }
        }
    }
    let mut result = Vec::new();
    for (index, (section, covered)) in sections.iter().zip(covered).enumerate() {
        let end = section.start_va + section.bytes.len() as u64;
        let mut cursor = section.start_va;
        for (start, stop) in covered.into_iter().chain(std::iter::once((end, end))) {
            if cursor < start {
                recover_gap(
                    section,
                    index,
                    (cursor, start),
                    &calls,
                    symbol_starts,
                    names,
                    &mut result,
                );
            }
            if start < stop {
                add_span(section, index, (start, stop), names, &mut result);
            }
            cursor = stop;
        }
    }
    result.sort_unstable_by_key(|s| s.start_va);
    result
}

fn add_span(
    section: &TextSection,
    index: usize,
    (start, end): Range,
    names: &BTreeMap<u64, String>,
    result: &mut Vec<FunctionSpan>,
) {
    let bytes =
        &section.bytes[(start - section.start_va) as usize..(end - section.start_va) as usize];
    if !bytes.is_empty() {
        result.push(FunctionSpan {
            start_va: start,
            end_va: end,
            bytes: bytes.to_vec(),
            raw_name: names.get(&start).cloned(),
            section_index: Some(index),
        });
    }
}

fn recover_gap(
    section: &TextSection,
    index: usize,
    (start, end): Range,
    calls: &BTreeSet<u64>,
    symbols: &BTreeSet<u64>,
    names: &BTreeMap<u64, String>,
    result: &mut Vec<FunctionSpan>,
) {
    let mut boundaries = BTreeSet::from([start, end]);
    boundaries.extend(symbols.range(start..end).copied());
    boundaries.extend(calls.range(start..end).copied());
    let mut previous = start;
    for boundary in boundaries.into_iter().skip(1) {
        recover_piece(section, index, (previous, boundary), names, result);
        previous = boundary;
    }
}

fn recover_piece(
    section: &TextSection,
    index: usize,
    (start, end): Range,
    names: &BTreeMap<u64, String>,
    result: &mut Vec<FunctionSpan>,
) {
    let bytes =
        &section.bytes[(start - section.start_va) as usize..(end - section.start_va) as usize];
    let mut decoder = Decoder::with_ip(64, bytes, start, DecoderOptions::NONE);
    let mut padding_start = None;
    let mut cursor = start;
    while decoder.can_decode() {
        let instruction = decoder.decode();
        let ip = instruction.ip();
        if matches!(instruction.mnemonic(), Mnemonic::Int3 | Mnemonic::Nop) {
            padding_start.get_or_insert(ip);
        } else if let Some(p) = padding_start.take()
            && ip - p >= 4
        {
            add_span(section, index, (cursor, p), names, result);
            cursor = ip;
        }
    }
    if let Some(p) = padding_start
        && (end - p >= 4 || p == cursor)
    {
        add_span(section, index, (cursor, p), names, result);
    } else {
        add_span(section, index, (cursor, end), names, result);
    }
}

fn fnv1a(bytes: impl IntoIterator<Item = u8>) -> u64 {
    fnv1a_extend(0xcbf29ce484222325, bytes)
}

fn fnv1a_extend(hash: u64, bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(hash, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    })
}

fn printable(b: u8) -> bool {
    b.is_ascii_graphic() || b == b' ' || matches!(b, b'\t' | b'\n' | b'\r')
}

fn index_strings(base: u64, bytes: &[u8], out: &mut BTreeMap<u64, u64>) {
    // Index complete printable runs ending in a NUL; include short strings
    // but do not index arbitrary suffixes of a longer string.
    let mut pos = 0;
    let mut ascii_long = BTreeSet::new();
    while pos < bytes.len() {
        let start = pos;
        while pos < bytes.len() && printable(bytes[pos]) {
            pos += 1;
        }
        if pos > start && bytes.get(pos) == Some(&0) {
            if pos - start > 1 {
                ascii_long.insert(base + start as u64);
            }
            out.insert(
                base + start as u64,
                fnv1a(bytes[start..pos].iter().copied()),
            );
        }
        pos += 1;
    }
    // UTF-16LE printable ASCII strings are common in PE/NativeAOT. Scan
    // both alignments, and hash logical characters for encoding independence.
    for alignment in 0..2 {
        let mut pos = alignment;
        while pos + 1 < bytes.len() {
            let start = pos;
            while pos + 1 < bytes.len() && printable(bytes[pos]) && bytes[pos + 1] == 0 {
                pos += 2;
            }
            if pos > start && bytes.get(pos..pos + 2) == Some(&[0, 0]) {
                out.insert(
                    base + start as u64,
                    fnv1a(bytes[start..pos].iter().step_by(2).copied()),
                );
                // Remove the spurious one-byte ASCII entries inside UTF-16.
                for inner in (start + 2..pos).step_by(2) {
                    out.remove(&(base + inner as u64));
                }
            }
            pos += 2;
        }
    }
    // Decode printable non-ASCII UTF-16LE as well, including surrogate pairs.
    // A wide run must end at a complete NUL code unit. Because arbitrary
    // constants can resemble strings, keep an unambiguous ASCII run at the
    // same start address when the two encodings conflict.
    for alignment in 0..2 {
        let mut pos = alignment;
        while pos + 1 < bytes.len() {
            let start = pos;
            let mut hash = 0xcbf29ce484222325;
            let mut non_ascii = false;
            while let Some((ch, size)) = utf16_character(bytes, pos) {
                if !unicode_printable(ch) {
                    break;
                }
                non_ascii |= !ch.is_ascii();
                let mut encoded = [0; 4];
                hash = fnv1a_extend(hash, ch.encode_utf8(&mut encoded).bytes());
                pos += size;
            }
            if non_ascii && bytes.get(pos..pos + 2) == Some(&[0, 0]) {
                let address = base + start as u64;
                if !ascii_long.contains(&address) {
                    out.insert(address, hash);
                    for inner in (start + 2..pos).step_by(2) {
                        if printable(bytes[inner])
                            && bytes[inner + 1] == 0
                            && !ascii_long.contains(&(base + inner as u64))
                        {
                            out.remove(&(base + inner as u64));
                        }
                    }
                }
            }
            pos += 2;
        }
    }
}

fn utf16_character(bytes: &[u8], offset: usize) -> Option<(char, usize)> {
    let first = u16::from_le_bytes(bytes.get(offset..offset.checked_add(2)?)?.try_into().ok()?);
    if (0xd800..=0xdbff).contains(&first) {
        let second = u16::from_le_bytes(
            bytes
                .get(offset + 2..offset.checked_add(4)?)?
                .try_into()
                .ok()?,
        );
        if !(0xdc00..=0xdfff).contains(&second) {
            return None;
        }
        let scalar = 0x10000 + (u32::from(first - 0xd800) << 10) + u32::from(second - 0xdc00);
        char::from_u32(scalar).map(|ch| (ch, 4))
    } else {
        char::from_u32(u32::from(first)).map(|ch| (ch, 2))
    }
}

fn unicode_printable(ch: char) -> bool {
    let scalar = u32::from(ch);
    (!ch.is_control() || matches!(ch, '\t' | '\r' | '\n'))
        && !(0xfdd0..=0xfdef).contains(&scalar)
        && scalar & 0xffff < 0xfffe
}

fn load_jit(bytes: &[u8], require_footer: bool) -> Result<LoadedImage, String> {
    let text =
        std::str::from_utf8(bytes).map_err(|_| "Unsupported binary or non-UTF-8 JIT dump")?;
    let mut image = LoadedImage {
        format: BinaryFormat::RyuJit,
        image_base: 0x1000,
        ..Default::default()
    };
    let mut current: Option<(String, Vec<u8>)> = None;
    let mut next_va = image.image_base;
    let mut pending_alignment = false;
    let mut in_rwd = false;
    let finish_without_footer = |method: (String, Vec<u8>),
                                 image: &mut LoadedImage,
                                 next_va: &mut u64| {
        if require_footer {
            return Err(format!(
                "RyuJIT method {}: missing '; Total bytes of code' footer required by --fail-on-*",
                method.0
            ));
        }
        finish_jit(method, image, next_va)
    };
    for line in text.lines() {
        let line = line.trim().trim_start_matches('\u{feff}');
        if let Some(name) = line.strip_prefix("; Assembly listing for method ") {
            if let Some(method) = current.take() {
                finish_without_footer(method, &mut image, &mut next_va)?;
            }
            if name.trim().is_empty() {
                return Err("Empty RyuJIT method name".into());
            }
            current = Some((name.trim().to_owned(), Vec::new()));
            pending_alignment = false;
            in_rwd = false;
            continue;
        }
        let Some((name, code)) = current.as_mut() else {
            continue;
        };
        if line.starts_with("; Emitting ") {
            if line.contains("ARM") || line.split_whitespace().any(|token| token == "X86") {
                return Err("Only x86-64 RyuJIT dumps are supported".into());
            }
            let abi = if line.contains("Windows") {
                CallAbi::Win64
            } else if line.contains("Unix") || line.contains("Linux") || line.contains("macOS") {
                CallAbi::SysV
            } else {
                CallAbi::Unknown
            };
            if abi != CallAbi::Unknown {
                if image.abi != CallAbi::Unknown && image.abi != abi {
                    return Err("Mixed calling conventions in RyuJIT dump".into());
                }
                image.abi = abi;
            }
        }
        if let Some(total) = line.strip_prefix("; Total bytes of code ") {
            let expected: usize = total
                .trim()
                .parse()
                .map_err(|_| "Invalid RyuJIT code byte count")?;
            if code.len() != expected {
                return Err(format!(
                    "RyuJIT method {name}: expected {expected} emitted bytes, got {} (enable DOTNET_JitDisasmWithCodeBytes=1)",
                    code.len()
                ));
            }
            if let Some(method) = current.take() {
                finish_jit(method, &mut image, &mut next_va)?;
            }
            continue;
        }
        if line.starts_with("G_M") {
            in_rwd = false;
            if let Some((_, offset)) = line.split_once("offset=0x") {
                let token = offset
                    .split_whitespace()
                    .next()
                    .ok_or("Missing RyuJIT block offset")?;
                let offset =
                    usize::from_str_radix(token, 16).map_err(|_| "Invalid RyuJIT block offset")?;
                // RyuJIT can omit part of its alignment padding from the
                // printed hex bytes. Recover only a bounded positive gap
                // immediately following a validated alignment directive.
                // Keep offsets consistent with emitted branch displacements;
                // use single-byte NOPs for padding whose encoding is unknown.
                if pending_alignment && offset > code.len() && offset - code.len() <= 15 {
                    code.resize(offset, 0x90);
                }
                if offset != code.len() {
                    return Err(format!(
                        "RyuJIT method {name}: block offset {offset:#x}, but {} emitted bytes (enable DOTNET_JitDisasmWithCodeBytes=1)",
                        code.len()
                    ));
                }
            }
            pending_alignment = false;
            continue;
        }
        // RWD labels describe read-only constants, not executable bytes.
        if line.starts_with("RWD") {
            in_rwd = true;
            continue;
        }
        if line.is_empty() || line.starts_with(';') || line.ends_with(':') {
            continue;
        }
        let mut fields = line.split_whitespace();
        let Some(first) = fields.next() else {
            continue;
        };
        // Jump tables can span multiple unlabelled data directive lines.
        if in_rwd && matches!(first, "db" | "dw" | "dd" | "dq") {
            continue;
        }
        in_rwd = false;
        let second = fields.next();
        if first == "align" {
            if alignment_count(second)? == 0 {
                pending_alignment = true;
                continue;
            }
            return Err(format!("Missing RyuJIT alignment bytes in method {name}"));
        }
        let alignment = if second == Some("align") {
            Some(alignment_count(fields.next())?)
        } else {
            None
        };
        if !first.bytes().all(|b| b.is_ascii_hexdigit()) || first.len() < 2 {
            return Err(format!(
                "Missing or malformed instruction bytes in RyuJIT method {name}; enable DOTNET_JitDisasmWithCodeBytes=1"
            ));
        }
        if first.len() % 2 != 0 || (alignment.is_none() && first.len() > 30) {
            return Err(format!("Invalid instruction bytes in RyuJIT method {name}"));
        }
        let mut instruction_bytes = Vec::new();
        append_hex(first, &mut instruction_bytes)?;
        // RyuJIT emits a single contiguous hex token. Do not treat
        // hex-looking mnemonic/operand text as additional machine bytes.
        let mut decoder = Decoder::new(64, &instruction_bytes, DecoderOptions::NONE);
        let valid = if let Some(count) = alignment {
            count == instruction_bytes.len()
                && decoder.iter().all(|instruction| {
                    !instruction.is_invalid() && instruction.mnemonic() == Mnemonic::Nop
                })
        } else {
            !decoder.decode().is_invalid() && !decoder.can_decode()
        };
        if !valid {
            return Err(format!(
                "Invalid x86-64 instruction bytes in RyuJIT method {name}: {first}"
            ));
        }
        code.extend(instruction_bytes);
        pending_alignment = alignment.is_some();
    }
    if let Some(method) = current {
        finish_without_footer(method, &mut image, &mut next_va)?;
    }
    if image.functions.is_empty() {
        return Err(
            "Unsupported input: no RyuJIT assembly listing with emitted code bytes found".into(),
        );
    }
    let last = image.functions.last().ok_or("Missing JIT function")?;
    image.image_size = last.end_va - image.image_base;
    Ok(image)
}

fn alignment_count(token: Option<&str>) -> Result<usize, String> {
    token
        .and_then(|s| s.strip_prefix('['))
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| "Invalid RyuJIT alignment byte count".into())
}

fn append_hex(token: &str, bytes: &mut Vec<u8>) -> Result<(), String> {
    for pair in token.as_bytes().as_chunks::<2>().0 {
        let pair = std::str::from_utf8(pair).map_err(|_| "Invalid instruction hex")?;
        bytes.push(u8::from_str_radix(pair, 16).map_err(|_| "Invalid instruction hex")?);
    }
    Ok(())
}

fn finish_jit(
    (name, bytes): (String, Vec<u8>),
    image: &mut LoadedImage,
    next_va: &mut u64,
) -> Result<(), String> {
    if bytes.is_empty() {
        return Err(format!(
            "RyuJIT method {name} has no emitted bytes; enable DOTNET_JitDisasmWithCodeBytes=1"
        ));
    }
    let start = *next_va;
    let end = start
        .checked_add(bytes.len() as u64)
        .ok_or("JIT address overflow")?;
    *next_va = end.checked_add(0xf).ok_or("JIT address overflow")? & !0xf;
    let index = image.text_sections.len();
    image.native_symbols.insert(start, name.clone());
    image.text_sections.push(TextSection {
        name: name.clone(),
        start_va: start,
        bytes: bytes.clone(),
    });
    image.functions.push(FunctionSpan {
        start_va: start,
        end_va: end,
        bytes,
        raw_name: Some(name),
        section_index: Some(index),
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w16(b: &mut [u8], at: usize, n: u16) {
        b[at..at + 2].copy_from_slice(&n.to_le_bytes());
    }

    fn w32(b: &mut [u8], at: usize, n: u32) {
        b[at..at + 4].copy_from_slice(&n.to_le_bytes());
    }

    fn w64(b: &mut [u8], at: usize, n: u64) {
        b[at..at + 8].copy_from_slice(&n.to_le_bytes());
    }

    fn put(b: &mut [u8], at: usize, value: &[u8]) {
        b[at..at + value.len()].copy_from_slice(value);
    }

    fn assert_spans(image: &LoadedImage) {
        assert!(
            image
                .functions
                .windows(2)
                .all(|p| p[0].end_va <= p[1].start_va)
        );
        for f in &image.functions {
            let s = &image.text_sections[f.section_index.unwrap()];
            assert!(f.start_va < f.end_va);
            assert_eq!(f.end_va - f.start_va, f.bytes.len() as u64);
            let offset = (f.start_va - s.start_va) as usize;
            assert_eq!(f.bytes, s.bytes[offset..offset + f.bytes.len()]);
        }
    }

    #[test]
    fn gaps_split_at_calls_and_padding() {
        let mut bytes = vec![0xe8, 7, 0, 0, 0, 0xc3]; // call 0x100c; ret
        bytes.extend([0xcc; 4]);
        bytes.extend([0xf8, 0xc3]); // clc; ret, rather than extending the padding run
        bytes.extend([0x31, 0xc0, 0xc3]);
        bytes.extend([0x0f, 0x1f, 0x40, 0]);
        bytes.extend([0xc3, 0xcc, 0xcc]);
        let section = TextSection {
            name: ".text".into(),
            start_va: 0x1000,
            bytes,
        };
        let spans = discover_functions(
            &[section],
            &[(0x1000, 0x1006)],
            &BTreeSet::new(),
            &BTreeMap::new(),
            true,
        );
        assert_eq!(
            spans
                .iter()
                .map(|f| (f.start_va, f.end_va))
                .collect::<Vec<_>>(),
            [
                (0x1000, 0x1006),
                (0x100a, 0x100c),
                (0x100c, 0x100f),
                (0x1013, 0x1016)
            ]
        );
        let padding = TextSection {
            name: ".text".into(),
            start_va: 1,
            bytes: vec![0xcc, 0x90],
        };
        assert!(
            discover_functions(&[padding], &[], &BTreeSet::new(), &BTreeMap::new(), true)
                .is_empty()
        );
    }

    // Two COFF code sections with the same original VA and three function
    // symbols. The fixture is independent of the host compiler.
    fn coff_fixture() -> Vec<u8> {
        let mut b = vec![0; 164];
        w16(&mut b, 0, 0x8664);
        w16(&mut b, 2, 2);
        w32(&mut b, 8, 106);
        w32(&mut b, 12, 3);
        for (i, name) in [b".text$a", b".text$b"].into_iter().enumerate() {
            let at = 20 + i * 40;
            put(&mut b, at, name);
            w32(&mut b, at + 16, 3);
            w32(&mut b, at + 20, 100 + i as u32 * 3);
            w32(&mut b, at + 36, 0x6000_1020);
        }
        put(&mut b, 100, &[0xc3, 0x90, 0xc3, 0x31, 0xc0, 0xc3]);
        for (i, (name, value, section)) in [
            (b"first".as_slice(), 0, 1),
            (b"second".as_slice(), 2, 1),
            (b"third".as_slice(), 0, 2),
        ]
        .into_iter()
        .enumerate()
        {
            let at = 106 + i * 18;
            put(&mut b, at, name);
            w32(&mut b, at + 8, value);
            w16(&mut b, at + 12, section);
            w16(&mut b, at + 14, 0x20);
            b[at + 16] = 2;
        }
        w32(&mut b, 160, 4);
        b
    }

    #[test]
    fn coff_rebases_sections_and_splits_symbols() {
        let image = load_bytes(&coff_fixture(), false).unwrap();
        assert_eq!(
            (image.format, image.abi),
            (BinaryFormat::Coff, CallAbi::Win64)
        );
        assert_eq!(image.text_sections.len(), 2);
        assert_eq!(
            image
                .functions
                .iter()
                .map(|f| (f.raw_name.as_deref().unwrap(), f.bytes.len()))
                .collect::<Vec<_>>(),
            [("first", 2), ("second", 1), ("third", 3)]
        );
        assert_ne!(
            image.text_sections[0].start_va,
            image.text_sections[1].start_va
        );
        assert_spans(&image);
    }

    // PE with one adjacent and one disjoint chained unwind fragment, plus
    // an independent function in between and named/ordinal imports.
    fn pe_fixture() -> Vec<u8> {
        let mut b = vec![0; 0xc00];
        put(&mut b, 0, b"MZ");
        w32(&mut b, 0x3c, 0x80);
        put(&mut b, 0x80, b"PE\0\0");
        w16(&mut b, 0x84, 0x8664);
        w16(&mut b, 0x86, 4);
        w16(&mut b, 0x94, 0xf0);
        w16(&mut b, 0x96, 0x22);
        let opt = 0x98;
        w16(&mut b, opt, 0x20b);
        w32(&mut b, opt + 16, 0x1000);
        w32(&mut b, opt + 20, 0x1000);
        w64(&mut b, opt + 24, 0x140000000);
        w32(&mut b, opt + 32, 0x1000);
        w32(&mut b, opt + 36, 0x200);
        w32(&mut b, opt + 56, 0x5000);
        w32(&mut b, opt + 60, 0x400);
        w16(&mut b, opt + 68, 3);
        w32(&mut b, opt + 108, 16);
        for (index, rva, size) in [(0, 0x3080, 0x80), (1, 0x4000, 40), (3, 0x2000, 48)] {
            w32(&mut b, opt + 112 + index * 8, rva);
            w32(&mut b, opt + 116 + index * 8, size);
        }
        for (i, (name, size, flags)) in [
            (b".text".as_slice(), 0x20, 0x6000_0020),
            (b".pdata".as_slice(), 48, 0x4000_0040),
            (b".rdata".as_slice(), 0x200, 0x4000_0040),
            (b".idata".as_slice(), 0x200, 0xc000_0040),
        ]
        .into_iter()
        .enumerate()
        {
            let at = 0x188 + i * 40;
            put(&mut b, at, name);
            w32(&mut b, at + 8, size);
            w32(&mut b, at + 12, 0x1000 + i as u32 * 0x1000);
            w32(&mut b, at + 16, 0x200);
            w32(&mut b, at + 20, 0x400 + i as u32 * 0x200);
            w32(&mut b, at + 36, flags);
        }
        b[0x400..0x420].fill(0xcc);
        b[0x400..0x40a].fill(0x90);
        b[0x409] = 0xc3;
        put(&mut b, 0x40e, &[0x31, 0xc0, 0xc3]);
        put(&mut b, 0x414, &[0x90, 0x90, 0x90, 0xc3]);
        let entries = [
            [0x1000, 0x1005, 0x3000],
            [0x1005, 0x100a, 0x3010],
            [0x100e, 0x1011, 0x3030],
            [0x1014, 0x1018, 0x3040],
        ];
        for (i, entry) in entries.iter().enumerate() {
            for (j, value) in entry.iter().enumerate() {
                w32(&mut b, 0x600 + i * 12 + j * 4, *value);
            }
        }
        b[0x800] = 1;
        put(&mut b, 0x810, &[0x21, 0, 1, 0]); // odd count: chain at +8
        for (i, value) in entries[0].iter().enumerate() {
            w32(&mut b, 0x818 + i * 4, *value);
        }
        b[0x830] = 1;
        b[0x840] = 0x21;
        for (i, value) in entries[1].iter().enumerate() {
            w32(&mut b, 0x844 + i * 4, *value);
        }
        for (offset, value) in [
            (12, 0x30c0),
            (16, 1),
            (20, 1),
            (24, 1),
            (28, 0x30b0),
            (32, 0x30b4),
            (36, 0x30b8),
        ] {
            w32(&mut b, 0x880 + offset, value);
        }
        w32(&mut b, 0x8b0, 0x1000);
        w32(&mut b, 0x8b4, 0x30c8);
        put(&mut b, 0x8c0, b"test.dll\0");
        put(&mut b, 0x8c8, b"parent\0");
        w32(&mut b, 0xa00, 0x4040);
        w32(&mut b, 0xa0c, 0x4080);
        w32(&mut b, 0xa10, 0x4060);
        for at in [0xa40, 0xa60] {
            w64(&mut b, at, 0x4090);
            w64(&mut b, at + 8, 0x8000_0000_0000_0007);
        }
        put(&mut b, 0xa80, b"example.dll\0");
        put(&mut b, 0xa92, b"Function\0");
        b
    }

    #[test]
    fn pe_chains_exports_and_imports() {
        let image = load_bytes(&pe_fixture(), false).unwrap();
        let base = 0x140000000;
        assert_eq!(
            (image.format, image.abi, image.image_base, image.image_size),
            (BinaryFormat::Pe64, CallAbi::Win64, base, 0x5000)
        );
        assert_eq!(
            image
                .functions
                .iter()
                .map(|f| (f.start_va - base, f.end_va - base, f.raw_name.as_deref()))
                .collect::<Vec<_>>(),
            [
                (0x1000, 0x100a, Some("parent")),
                (0x100e, 0x1011, None),
                (0x1014, 0x1018, Some("parent"))
            ]
        );
        assert_eq!(
            image.iat_thunks.get(&(base + 0x4060)).map(String::as_str),
            Some("example.dll!Function")
        );
        assert_eq!(
            image.iat_thunks.get(&(base + 0x4068)).map(String::as_str),
            Some("example.dll!#7")
        );
        assert!(image.rdata_bytes.contains_key(&(base + 0x3000)));
        assert!(!image.rdata_bytes.contains_key(&(base + 0x4000)));
        assert_spans(&image);
        let mut cyclic = pe_fixture();
        w32(&mut cyclic, 0x820, 0x3010);
        assert!(load_bytes(&cyclic, false).unwrap_err().contains("Cyclic"));
    }

    #[test]
    fn pe_opaque_unwind_metadata_keeps_the_runtime_function_range() {
        let mut opaque = pe_fixture();
        // Elden Ring contains records whose bytes are not a supported
        // UNWIND_INFO header. This one looks like version 3 with reserved
        // flags set; interpreting its random payload as CHAININFO used to
        // fabricate a parent with UnwindData RVA 4 and abort the whole audit.
        put(&mut opaque, 0x830, &[0xab, 0xf0, 0x84, 0x17]);
        w32(&mut opaque, 0x93c, 5);
        w32(&mut opaque, 0x940, 0x1efdd2);
        w32(&mut opaque, 0x944, 4);

        let image = load_bytes(&opaque, false).unwrap();
        let base = image.image_base;
        assert!(image.functions.iter().any(|function| {
            function.start_va == base + 0x100e && function.end_va == base + 0x1011
        }));
        assert!(
            !image
                .functions
                .iter()
                .any(|function| function.start_va == base + 5)
        );
    }

    #[test]
    fn pe_indirect_runtime_function_uses_its_parent_entry() {
        let mut indirect = pe_fixture();
        // The chain record describes the current fragment, while its tagged
        // UnwindData points to the parent RUNTIME_FUNCTION at .pdata + 0.
        w32(&mut indirect, 0x818, 0x1005);
        w32(&mut indirect, 0x81c, 0x100a);
        w32(&mut indirect, 0x820, 0x2001);

        let image = load_bytes(&indirect, false).unwrap();
        let base = image.image_base;
        assert!(image.functions.iter().any(|function| {
            function.start_va == base + 0x1000
                && function.end_va == base + 0x100a
                && function.raw_name.as_deref() == Some("parent")
        }));
        assert!(!image.functions.iter().any(|function| {
            function.start_va == base + 0x1005 && function.end_va == base + 0x100a
        }));
    }

    #[test]
    fn pe_malformed_chained_parent_falls_back_to_the_outer_range() {
        let mut malformed = pe_fixture();
        // The parent record is structurally readable but points at .rdata,
        // not an executable section. Do not let that bad link poison the
        // otherwise valid outer function range.
        w32(&mut malformed, 0x844, 0x3000);
        w32(&mut malformed, 0x848, 0x3004);
        w32(&mut malformed, 0x84c, 0x3000);

        let image = load_bytes(&malformed, false).unwrap();
        let base = image.image_base;
        assert!(image.functions.iter().any(|function| {
            function.start_va == base + 0x1014
                && function.end_va == base + 0x1018
                && function.raw_name.is_none()
        }));
        assert!(image.functions.iter().any(|function| {
            function.start_va == base + 0x1000
                && function.end_va == base + 0x100a
                && function.raw_name.as_deref() == Some("parent")
        }));
    }

    #[test]
    fn pe_indirect_pointer_cannot_treat_other_section_bytes_as_a_parent() {
        let mut indirect = pe_fixture();
        // A tagged RVA into .rdata is not a RUNTIME_FUNCTION table entry, even
        // if the bytes there happen to decode as one.
        w32(&mut indirect, 0x620, 0x3061);
        w32(&mut indirect, 0x860, 0x1000);
        w32(&mut indirect, 0x864, 0x100a);
        w32(&mut indirect, 0x868, 0x3000);

        let image = load_bytes(&indirect, false).unwrap();
        let base = image.image_base;
        assert!(image.functions.iter().any(|function| {
            function.start_va == base + 0x100e
                && function.end_va == base + 0x1011
                && function.raw_name.is_none()
        }));
    }

    struct ElfSection<'a> {
        name: &'a str,
        kind: u32,
        flags: u64,
        address: u64,
        data: Vec<u8>,
        link: u32,
        info: u32,
        entry_size: u64,
    }

    // Independent ELF64 fixture: an FDE, a named symbol, an uncovered
    // call target and a CET PLT entry backed by a dynamic relocation.
    fn elf_fixture() -> Vec<u8> {
        let mut text = vec![0xcc; 24];
        put(&mut text, 0, &[0xe8, 0x0b, 0, 0, 0, 0xc3]);
        put(&mut text, 8, &[0x31, 0xc0, 0xc3]);
        put(&mut text, 16, &[0x31, 0xc0, 0xc3]);
        let mut frame = vec![0; 44];
        w32(&mut frame, 0, 12); // CIE
        put(&mut frame, 8, &[1, 0, 1, 0x78, 16, 0x0c, 7, 8]);
        w32(&mut frame, 16, 20); // FDE
        w32(&mut frame, 20, 20);
        w64(&mut frame, 24, 0x401000);
        w64(&mut frame, 32, 6);
        let mut symbols = vec![0; 48];
        w32(&mut symbols, 24, 1);
        symbols[28] = 0x12; // STB_GLOBAL | STT_FUNC
        w16(&mut symbols, 30, 1);
        w64(&mut symbols, 32, 0x401008);
        w64(&mut symbols, 40, 3);
        let mut dynamic = vec![0; 48];
        w32(&mut dynamic, 24, 1);
        dynamic[28] = 0x12;
        let mut relocation = vec![0; 24];
        w64(&mut relocation, 0, 0x404000);
        w64(
            &mut relocation,
            8,
            (1u64 << 32) | u64::from(object::elf::R_X86_64_JUMP_SLOT),
        );
        let mut plt = vec![0xf3, 0x0f, 0x1e, 0xfa, 0xff, 0x25, 0xf6, 0x2e, 0, 0];
        plt.extend([0x90; 6]);
        let mut sections = vec![
            ElfSection {
                name: ".text",
                kind: 1,
                flags: 6,
                address: 0x401000,
                data: text,
                link: 0,
                info: 0,
                entry_size: 0,
            },
            ElfSection {
                name: ".eh_frame",
                kind: 1,
                flags: 2,
                address: 0x402000,
                data: frame,
                link: 0,
                info: 0,
                entry_size: 0,
            },
            ElfSection {
                name: ".strtab",
                kind: 3,
                flags: 0,
                address: 0,
                data: b"\0named\0".to_vec(),
                link: 0,
                info: 0,
                entry_size: 0,
            },
            ElfSection {
                name: ".symtab",
                kind: 2,
                flags: 0,
                address: 0,
                data: symbols,
                link: 3,
                info: 1,
                entry_size: 24,
            },
            ElfSection {
                name: ".dynstr",
                kind: 3,
                flags: 2,
                address: 0x403000,
                data: b"\0external\0".to_vec(),
                link: 0,
                info: 0,
                entry_size: 0,
            },
            ElfSection {
                name: ".dynsym",
                kind: 11,
                flags: 2,
                address: 0x403020,
                data: dynamic,
                link: 5,
                info: 1,
                entry_size: 24,
            },
            ElfSection {
                name: ".rela.plt",
                kind: 4,
                flags: 2,
                address: 0x403100,
                data: relocation,
                link: 6,
                info: 8,
                entry_size: 24,
            },
            ElfSection {
                name: ".plt.sec",
                kind: 1,
                flags: 6,
                address: 0x401100,
                data: plt,
                link: 0,
                info: 0,
                entry_size: 16,
            },
            ElfSection {
                name: ".got.plt",
                kind: 1,
                flags: 3,
                address: 0x404000,
                data: vec![0; 8],
                link: 0,
                info: 0,
                entry_size: 8,
            },
            ElfSection {
                name: ".shstrtab",
                kind: 3,
                flags: 0,
                address: 0,
                data: Vec::new(),
                link: 0,
                info: 0,
                entry_size: 0,
            },
        ];
        let mut names = vec![0];
        let mut name_offsets = Vec::new();
        for section in &sections {
            name_offsets.push(names.len() as u32);
            names.extend(section.name.bytes());
            names.push(0);
        }
        sections.last_mut().unwrap().data = names;
        let mut data = vec![0; 64];
        put(&mut data, 0, b"\x7fELF\x02\x01\x01");
        w16(&mut data, 16, 2);
        w16(&mut data, 18, 62);
        w32(&mut data, 20, 1);
        w64(&mut data, 24, 0x401000);
        w16(&mut data, 52, 64);
        w16(&mut data, 54, 56);
        w16(&mut data, 58, 64);
        w16(&mut data, 60, (sections.len() + 1) as u16);
        w16(&mut data, 62, sections.len() as u16);
        let mut headers = vec![0; 64];
        for (section, name) in sections.into_iter().zip(name_offsets) {
            let offset = data.len().next_multiple_of(8);
            data.resize(offset, 0);
            data.extend(&section.data);
            let mut header = [0; 64];
            w32(&mut header, 0, name);
            w32(&mut header, 4, section.kind);
            w64(&mut header, 8, section.flags);
            w64(&mut header, 16, section.address);
            w64(&mut header, 24, offset as u64);
            w64(&mut header, 32, section.data.len() as u64);
            w32(&mut header, 40, section.link);
            w32(&mut header, 44, section.info);
            w64(&mut header, 48, 8);
            w64(&mut header, 56, section.entry_size);
            headers.extend(header);
        }
        let offset = data.len().next_multiple_of(8);
        data.resize(offset, 0);
        w64(&mut data, 40, offset as u64);
        data.extend(headers);
        data
    }

    #[test]
    fn elf_fdes_symbols_leaf_calls_and_cet_plt_are_mapped() {
        let image = load_bytes(&elf_fixture(), false).unwrap();
        assert_eq!(
            (image.format, image.abi),
            (BinaryFormat::Elf, CallAbi::SysV)
        );
        assert_eq!(
            image
                .functions
                .iter()
                .map(|f| (f.start_va, f.bytes.len(), f.raw_name.as_deref()))
                .collect::<Vec<_>>(),
            [
                (0x401000, 6, None),
                (0x401008, 3, Some("named")),
                (0x401010, 3, None),
                (0x401100, 10, None)
            ]
        );
        assert_eq!(
            image.iat_thunks.get(&0x401100).map(String::as_str),
            Some("external")
        );
        assert_eq!(
            image.iat_thunks.get(&0x404000).map(String::as_str),
            Some("external")
        );
        assert_spans(&image);
    }

    #[test]
    fn rdata_indexes_ascii_wide_strings_and_surrogates() {
        let mut data = b"hello\0\0\0".to_vec();
        let wide = data.len();
        for word in "AΩ😀".encode_utf16().chain([0]) {
            data.extend(word.to_le_bytes());
        }
        data.extend([0; 4]);
        let ascii_wide = data.len();
        for word in "wide".encode_utf16().chain([0]) {
            data.extend(word.to_le_bytes());
        }
        let mut strings = BTreeMap::new();
        index_strings(0x2000, &data, &mut strings);
        assert_eq!(strings.get(&0x2000), Some(&0xa430d84680aabd0b));
        assert_eq!(
            strings.get(&(0x2000 + wide as u64)),
            Some(&fnv1a("AΩ😀".bytes()))
        );
        assert_eq!(
            strings.get(&(0x2000 + ascii_wide as u64)),
            Some(&fnv1a("wide".bytes()))
        );
        assert!(!strings.contains_key(&(0x2000 + ascii_wide as u64 + 2)));
    }

    #[test]
    fn ryujit_uses_real_machine_bytes_and_keeps_duplicate_methods() {
        let dump = b"\xef\xbb\xbf; Assembly listing for method Program:Transform() (FullOpts)\r\n\
; Emitting BLENDED_CODE for generic X64 + VEX on Windows\n\
G_M000_IG02: ;; offset=0x0000\n\
       C5F81002             vmovups xmm0, xmmword ptr [rdx]\n\
       C4C1781008           vmovups xmm1, xmmword ptr [r8]\n\
       C4C271A801           vfmadd213ps xmm0, xmm1, xmmword ptr [r9]\n\
       C5F81101             vmovups xmmword ptr [rcx], xmm0\n\
       488BC1               mov rax, rcx\n\
G_M000_IG03: ;; offset=0x0015\n\
       C3 ret\n\
; Total bytes of code 22\n\
; Assembly listing for method Program:Transform() (FullOpts)\n\
       align [0 bytes for IG02]\n\
       0F1F80000000000F1F840000000000 align [15 bytes for IG03]\n\
G_M001_IG03: ;; offset=0x000f\n\
       C3 ret\n\
; Total bytes of code 16\n";
        let image = load_bytes(dump, false).unwrap();
        assert_eq!(
            (image.format, image.abi),
            (BinaryFormat::RyuJit, CallAbi::Win64)
        );
        assert_eq!(image.functions.len(), 2);
        assert_eq!(image.functions[0].bytes.len(), 22);
        assert_eq!(image.functions[1].bytes.len(), 16);
        assert_eq!(image.functions[0].raw_name, image.functions[1].raw_name);
        let instructions: Vec<_> =
            Decoder::new(64, &image.functions[0].bytes, DecoderOptions::NONE)
                .into_iter()
                .collect();
        assert_eq!(instructions.len(), 6);
        assert_eq!(instructions[2].mnemonic(), Mnemonic::Vfmadd213ps);
        assert_eq!(instructions[2].op0_register(), iced_x86::Register::XMM0);
        assert_spans(&image);
    }

    #[test]
    fn malformed_inputs_return_errors_without_panics() {
        for bytes in [
            b"".as_slice(),
            b"MZ",
            b"\x7fELF",
            &[0x64, 0x86],
            b"random data",
            b"; Assembly listing for method Missing\nmov rax, rcx\n",
            b"; Assembly listing for method Bad\n0F ret\n",
            b"; Assembly listing for method Bad\nC3 ret\n; Total bytes of code 2\n",
            b"; Assembly listing for method Bad\nC3 ret\nG_M000_IG02: ;; offset=0x0002\n",
            b"; Assembly listing for method Bad\nalign [4 bytes for IG02]\n",
            b"; Assembly listing for method Bad\nC3 align [1 bytes for IG02]\n",
            b"; Assembly listing for method Bad\n90 align [1 bytes for IG02]\nG_M000_IG02: ;; offset=0x1000\nC3 ret\n",
        ] {
            assert!(load_bytes(bytes, false).is_err(), "{bytes:?}");
        }
        let mut overflow = pe_fixture();
        w64(&mut overflow, 0x98 + 24, u64::MAX - 0x800);
        assert!(
            load_bytes(&overflow, false)
                .unwrap_err()
                .contains("PE section address overflow")
        );
        let mut overflow = pe_fixture();
        w64(&mut overflow, 0x98 + 24, 0xffff_ffff_ffff_0000);
        let table = overflow.len();
        overflow.resize(table + 22, 0);
        w32(&mut overflow, 0x8c, table as u32);
        w32(&mut overflow, 0x90, 1);
        put(&mut overflow, table, b"badfn");
        w32(&mut overflow, table + 8, 0x10000);
        w16(&mut overflow, table + 12, 1);
        w16(&mut overflow, table + 14, 0x20);
        overflow[table + 16] = 2;
        w32(&mut overflow, table + 18, 4);
        assert!(
            load_bytes(&overflow, false)
                .unwrap_err()
                .contains("PE symbol address overflow")
        );
        for fixture in [coff_fixture(), pe_fixture(), elf_fixture()] {
            for len in (0..fixture.len()).step_by(7) {
                let _ = load_bytes(&fixture[..len], false);
            }
        }
    }

    #[test]
    fn ryujit_recovers_omitted_alignment_without_shifting_branch_targets() {
        // Reduced from a real FullOpts dump: printed alignment is one NOP,
        // while the following block and total include four extra bytes.
        let dump = b"; Assembly listing for method Program:Alignment() (FullOpts)\n\
G_M000_IG01: ;; offset=0x0000\n\
       EB05 jmp SHORT G_M000_IG02\n\
       90 align [1 bytes for IG02]\n\
G_M000_IG02: ;; offset=0x0007\n\
       C3 ret\n\
RWD00 dd 00000007h ; case G_M000_IG02\n\
      dd 00000000h ; case G_M000_IG01\n\
; Total bytes of code 8\n";
        let image = load_bytes(dump, false).unwrap();
        let function = &image.functions[0];
        assert_eq!(
            function.bytes,
            [0xeb, 5, 0x90, 0x90, 0x90, 0x90, 0x90, 0xc3]
        );
        let branch =
            Decoder::with_ip(64, &function.bytes, function.start_va, DecoderOptions::NONE).decode();
        assert_eq!(branch.near_branch_target(), function.end_va - 1);
        assert_spans(&image);
    }

    #[test]
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    fn loads_own_native_binary_without_running_it() {
        let bytes = std::fs::read(std::env::current_exe().unwrap()).unwrap();
        let image = load_bytes(&bytes, false).unwrap();
        assert_eq!(
            image.format,
            if cfg!(windows) {
                BinaryFormat::Pe64
            } else {
                BinaryFormat::Elf
            }
        );
        assert!(!image.functions.is_empty());
        assert!(!image.rdata_bytes.is_empty());
        assert_spans(&image);
    }
}
