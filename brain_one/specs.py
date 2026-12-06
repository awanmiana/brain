"""Training spec pool - deliberately disjoint from the frozen target suite.

The target suite (`target.py`) is the measurement. Training data must never
come from it, or the benchmark is contaminated. `TRAIN_SPECS` keys are
checked against `SUITE` at import time.
"""

from __future__ import annotations

from typing import List

from .target import SUITE, Task

TRAIN_SPECS: List[Task] = [
    Task("add", "return the sum of a and b",
         "def NAME(a, b):\n    return a + b",
         ["assert NAME(2,3)==5", "assert NAME(-1,1)==0"],
         ["assert NAME(0,0)==0", "assert NAME(10,-4)==6"]),
    Task("is_palindrome", "return True if string s is a palindrome, else False",
         "def NAME(s):\n    return s == s[::-1]",
         ["assert NAME('aba')==True", "assert NAME('ab')==False", "assert NAME('')==True"],
         ["assert NAME('aa')==True", "assert NAME('abca')==False", "assert NAME('abcba')==True"]),
    Task("count_vowels", "count vowels (a,e,i,o,u, case-insensitive) in string s",
         "def NAME(s):\n    return sum(1 for c in s.lower() if c in 'aeiou')",
         ["assert NAME('hello')==2", "assert NAME('AEIOU')==5", "assert NAME('')==0"],
         ["assert NAME('Python')==1", "assert NAME('rhythm')==0"]),
    Task("nth_fib", "return the n-th Fibonacci number (0-indexed: fib(0)=0, fib(1)=1)",
         "def NAME(n):\n    a,b=0,1\n    for _ in range(n):\n        a,b=b,a+b\n    return a",
         ["assert NAME(0)==0", "assert NAME(1)==1", "assert NAME(10)==55"],
         ["assert NAME(2)==1", "assert NAME(7)==13", "assert NAME(12)==144"]),
    Task("factorial", "return n! (n>=0)",
         "def NAME(n):\n    r=1\n    for i in range(2,n+1):\n        r*=i\n    return r",
         ["assert NAME(0)==1", "assert NAME(5)==120", "assert NAME(1)==1"],
         ["assert NAME(3)==6", "assert NAME(7)==5040"]),
    Task("is_prime", "return True if integer n is prime, else False",
         "def NAME(n):\n    if n<2:\n        return False\n    i=2\n    while i*i<=n:\n        if n%i==0:\n            return False\n        i+=1\n    return True",
         ["assert NAME(2)==True", "assert NAME(4)==False", "assert NAME(1)==False"],
         ["assert NAME(17)==True", "assert NAME(9)==False", "assert NAME(0)==False", "assert NAME(13)==True"]),
    Task("gcd", "return greatest common divisor of a and b",
         "def NAME(a,b):\n    while b:\n        a,b=b,a%b\n    return abs(a)",
         ["assert NAME(12,18)==6", "assert NAME(7,13)==1", "assert NAME(0,5)==5"],
         ["assert NAME(100,75)==25", "assert NAME(17,17)==17"]),
    Task("sum_digits", "return sum of decimal digits of integer n (ignore sign)",
         "def NAME(n):\n    n=abs(n)\n    s=0\n    while n:\n        s+=n%10\n        n//=10\n    return s",
         ["assert NAME(123)==6", "assert NAME(0)==0", "assert NAME(10)==1"],
         ["assert NAME(-99)==18", "assert NAME(1000)==1"]),
    Task("collatz_length", "number of steps for n to reach 1 under Collatz (n=1 -> 0)",
         "def NAME(n):\n    c=0\n    while n!=1:\n        n = n//2 if n%2==0 else 3*n+1\n        c+=1\n    return c",
         ["assert NAME(1)==0", "assert NAME(2)==1", "assert NAME(6)==8"],
         ["assert NAME(3)==7", "assert NAME(7)==16"]),
    Task("second_max", "return second-largest distinct value in list xs",
         "def NAME(xs):\n    s=sorted(set(xs), reverse=True)\n    return s[1]",
         ["assert NAME([1,2,3])==2", "assert NAME([3,1,2])==2", "assert NAME([5,5,4])==4"],
         ["assert NAME([1,1,2])==1", "assert NAME([10,9,8,7])==9"]),
    Task("dedup_preserve_order", "remove duplicates from list xs preserving first-occurrence order",
         "def NAME(xs):\n    seen=set()\n    out=[]\n    for x in xs:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out",
         ["assert NAME([1,1,2,2,3])==[1,2,3]", "assert NAME([])==[]", "assert NAME([2,1,2])==[2,1]"],
         ["assert NAME([3,3,3,3])==[3]", "assert NAME([1,2,3])==[1,2,3]"]),
    Task("rotate_left", "rotate list xs left by n positions (n mod len), return new list",
         "def NAME(xs,n):\n    k = n % len(xs) if xs else 0\n    return xs[k:]+xs[:k]",
         ["assert NAME([1,2,3,4],1)==[2,3,4,1]", "assert NAME([1,2,3],0)==[1,2,3]", "assert NAME([],2)==[]"],
         ["assert NAME([1,2,3,4],4)==[1,2,3,4]", "assert NAME([1,2,3,4],5)==[2,3,4,1]"]),
    Task("flatten_one_level", "flatten one level: lists inside xs are extended, others appended",
         "def NAME(xs):\n    out=[]\n    for x in xs:\n        if isinstance(x,list):\n            out.extend(x)\n        else:\n            out.append(x)\n    return out",
         ["assert NAME([1,[2,3],4])==[1,2,3,4]", "assert NAME([[1],[2],[3]])==[1,2,3]", "assert NAME([1,2,3])==[1,2,3]"],
         ["assert NAME([])==[]", "assert NAME([[],1,[]])==[1]"]),
    Task("balanced_parens", "return True if parentheses in s are balanced, else False",
         "def NAME(s):\n    d=0\n    for c in s:\n        if c=='(':\n            d+=1\n        elif c==')':\n            d-=1\n        if d<0:\n            return False\n    return d==0",
         ["assert NAME('(())')==True", "assert NAME('(()')==False", "assert NAME('')==True"],
         ["assert NAME(')(')==False", "assert NAME('()()')==True", "assert NAME('((()))')==True"]),
    Task("run_length_encode", "run-length encode string s: 'aabbbc' -> 'a2b3c1'; '' -> ''",
         "def NAME(s):\n    out=[]\n    i=0\n    while i<len(s):\n        j=i\n        while j<len(s) and s[j]==s[i]:\n            j+=1\n        out.append(s[i]+str(j-i))\n        i=j\n    return ''.join(out)",
         ["assert NAME('aabbbc')=='a2b3c1'", "assert NAME('')==''", "assert NAME('aaa')=='a3'"],
         ["assert NAME('abc')=='a1b1c1'", "assert NAME('aabbaa')=='a2b2a2'"]),
    Task("title_case", "title-case string s (capitalize each word)",
         "def NAME(s):\n    return s.title()",
         ["assert NAME('hello world')=='Hello World'", "assert NAME('a')=='A'", "assert NAME('')==''"],
         ["assert NAME('hello   world')=='Hello   World'", "assert NAME('HELLO WORLD')=='Hello World'"]),
]

_overlap = {t.key for t in TRAIN_SPECS} & {t.key for t in SUITE}
if _overlap:
    raise RuntimeError("training specs overlap the frozen target suite: %s" % sorted(_overlap))
