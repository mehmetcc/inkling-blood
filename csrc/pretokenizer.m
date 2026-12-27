#import <Foundation/Foundation.h>

// Return UTF-8 byte lengths for the checkpoint's Unicode regex matches.
size_t inkling_split_bpe(uint32_t inkling, const uint8_t *data, size_t len,
                         uint64_t *lengths, size_t capacity) {
    @autoreleasepool {
        static NSRegularExpression *gpt2, *o200k;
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
        __block size_t count = 0;
        NSRegularExpression *regex = inkling ? o200k : gpt2;
        [regex enumerateMatchesInString:text options:0 range:NSMakeRange(0, text.length)
                             usingBlock:^(NSTextCheckingResult *match, NSMatchingFlags flags, BOOL *stop) {
            if (count == capacity) { *stop = YES; return; }
            lengths[count++] = [[text substringWithRange:match.range] lengthOfBytesUsingEncoding:NSUTF8StringEncoding];
        }];
        return count;
    }
}
