// No server or audio device required.
#import "../src/speech_chat.m"
#include <assert.h>

int main(void) {
  @autoreleasepool {
    SpeechConversation *d =
        [[SpeechConversation alloc] initWithInstruction:@"Use metric."];
    [d remember:@"failed" answer:@""];
    assert([d messagesFor:@"hello"].count == 2);
    for (int i = 0; i < 13; i++)
      [d remember:[@(i) stringValue] answer:[@(i + 1) stringValue]];
    NSArray *m = [d messagesFor:@"now"];
    assert(m.count == 26);
    assert([m[0][@"role"] isEqual:@"system"]);
    assert([m[0][@"content"] hasSuffix:@"Use metric."]);
    assert([m[1][@"role"] isEqual:@"user"] && [m[1][@"content"] isEqual:@"1"]);
    assert([m[24][@"role"] isEqual:@"assistant"] &&
           [m[24][@"content"] isEqual:@"13"]);
    assert([m.lastObject[@"content"] isEqual:@"now"]);
    [d remember:@"oversize"
         answer:[@"" stringByPaddingToLength:8200
                                  withString:@"é"
                             startingAtIndex:0]];
    assert([d messagesFor:@"now"].count == 2);

    BOOL limited = NO;
    NSDictionary *message =
        @{@"reasoning_content" : @"private", @"content" : @"spoken"};
    NSDictionary * (^response)(NSString *) = ^NSDictionary *(NSString *reason) {
      return @{
        @"choices" : @[ @{@"message" : message, @"finish_reason" : reason} ]
      };
    };
    assert([complete_content(response(@"stop"), &limited) isEqual:@"spoken"] &&
           !limited);
    assert(!complete_content(response(@"length"), &limited) && limited);
    assert(!complete_content(response(@"tool_calls"), &limited) && !limited);
    assert(!complete_content(@{@"choices" : @[]}, &limited));
    _Atomic bool cancel = true;
    assert(!speech_chat(SPEECH_QWEN, m, YES, &cancel));
  }
  return 0;
}
