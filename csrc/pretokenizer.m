#import <Foundation/Foundation.h>
#include <stdint.h>
#include <stddef.h>

// Compute UTF-8 byte length of an NSString subrange without allocating substrings.
static uint64_t utf8_len_of_range(NSString *text, NSRange range) {
    NSUInteger end = range.location + range.length;
    uint64_t bytes = 0;
    NSUInteger i = range.location;
    while (i < end) {
        unichar c = [text characterAtIndex:i];
        if (c < 0x80) {
            bytes += 1;
            i += 1;
        } else if (c < 0x800) {
            bytes += 2;
            i += 1;
        } else if (c >= 0xD800 && c <= 0xDBFF && (i + 1) < end) {
            unichar lo = [text characterAtIndex:(i + 1)];
            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                bytes += 4;
                i += 2;
            } else {
                bytes += 3;
                i += 1;
            }
        } else {
            bytes += 3;
            i += 1;
        }
    }
    return bytes;
}

// Return UTF-8 byte lengths for the checkpoint's Unicode regex matches.
// Returns 0 cleanly if input is invalid UTF-8 or regex unavailable.
size_t inkling_split_bpe(uint32_t inkling, const uint8_t *data, size_t len,
                         uint64_t *lengths, size_t capacity) {
    if (!data || len == 0 || !lengths || capacity == 0) return 0;
    @autoreleasepool {
        static NSRegularExpression *gpt2 = nil, *o200k = nil;
        static dispatch_once_t once;
        dispatch_once(&once, ^{
            NSString *contraction = @"(?i:'(?:s|t|re|ve|m|ll|d))?";
            NSString *upper = @"[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]";
            NSString *lower = @"[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]";
            NSString *prefix = @"[^\\r\\n\\p{L}\\p{N}]?";
            NSString *pattern = [NSClassFromString(@"NSString") stringWithFormat:
                @"%@%@*%@+%@|%@%@+%@*%@|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
                prefix, upper, lower, contraction, prefix, upper, lower, contraction];
            o200k = [NSClassFromString(@"NSRegularExpression") regularExpressionWithPattern:pattern options:0 error:nil];
            gpt2 = [NSClassFromString(@"NSRegularExpression") regularExpressionWithPattern:
                @"'(?:s|t|re|ve|m|ll|d)| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+"
                options:0 error:nil];
        });
        NSString *text = [[NSString alloc] initWithBytes:data length:len encoding:NSUTF8StringEncoding];
        NSRegularExpression *regex = inkling ? o200k : gpt2;
        if (!text || !regex) return 0;
        __block size_t count = 0;
        [regex enumerateMatchesInString:text options:0 range:NSMakeRange(0, text.length)
                             usingBlock:^(NSTextCheckingResult *match, NSMatchingFlags flags, BOOL *stop) {
            (void)flags;
            if (count == capacity) { *stop = YES; return; }
            lengths[count++] = utf8_len_of_range(text, match.range);
        }];
        return count;
    }
}
